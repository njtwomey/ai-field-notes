import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  Choice,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { vjp } from 'omai-engine/autodiff'
import { conv1d, receptiveField } from 'omai-engine/nn'
import { convOutputSize } from 'omai-engine/numerics/convolution'
import { Generator, keyFromPath } from 'omai-engine/random'
import { fromStorage, full, toFlat, zeros, type Value } from 'omai-engine/tensor'

/** Input positions 0 … N − 1; the largest field shown, 1 + 4 · 63 = 253, fits. */
const N = 257

type Pattern = 'plain' | 'strided' | 'dilated' | 'gridding' | 'hybrid'
type Layer = { kernel: number; stride: number; dilation: number; padding: number }

/** The stack: L layers of one kernel size, with the strides and dilations of the chosen pattern and same padding. */
function stack(pattern: Pattern, L: number, k: number): Layer[] {
  return Array.from({ length: L }, (_, l) => {
    const stride = pattern === 'strided' ? 2 : 1
    const dilation =
      pattern === 'dilated' ? 2 ** l : pattern === 'gridding' ? 2 : pattern === 'hybrid' ? [1, 2, 3][l % 3] : 1
    return { kernel: k, stride, dilation, padding: (dilation * (k - 1)) / 2 }
  })
}

/**
 * A stack of one-dimensional convolutions drawn as a tree of connections from one output unit down to the input,
 * with the unit's theoretical receptive field and its effective field, the gradient of the unit with respect to each
 * input position.
 */
export function DilationLadder() {
  const t = useTokens()
  const { values, set } = useParams({
    pattern: 'dilated' as Pattern,
    layers: 4,
    kernel: '3' as '3' | '5',
    weights: 'uniform' as 'uniform' | 'random',
    unit: 128,
  })
  const k = Number(values.kernel)
  const L = values.layers

  const net = useMemo(() => {
    const layers = stack(values.pattern, L, k)
    const fields = receptiveField(layers).map((r) => ({ size: r.size[0] ?? 1, jump: r.jump[0] ?? 1 }))
    const kernels = layers.map((_, l) =>
      values.weights === 'uniform'
        ? full([1, 1, k], 1 / k)
        : new Generator(keyFromPath(0, 'receptive-field/weights', l)).normal([1, 1, k], 0, 1 / Math.sqrt(k)),
    )
    const f = (x: Value) =>
      layers.reduce<Value>(
        (h, layer, l) =>
          conv1d(h, kernels[l] ?? full([1, 1, k], 1 / k), {
            stride: layer.stride,
            dilation: layer.dilation,
            padding: layer.padding,
          }),
        x,
      )
    // Output length of the stack, from the same arithmetic as the layers.
    const m = layers.reduce((n, l) => convOutputSize(n, l.kernel, l.stride, l.padding, l.dilation), N)
    return { layers, fields, f, outputs: m }
  }, [values.pattern, L, k, values.weights])

  const top = net.fields[L] ?? { size: 1, jump: 1 }
  // The output unit nearest the handle; with same padding, unit i of the top layer is centred on input i · jump.
  const index = Math.min(Math.max(Math.round(values.unit / top.jump), 0), net.outputs - 1)
  const centre = index * top.jump

  const tree = useMemo(() => {
    // Every connection as one NaN-separated polyline.
    const segments: { x: number[]; y: number[] } = { x: [], y: [] }
    const nodes: { x: number[]; y: number[] } = { x: [centre], y: [L] }
    let level = new Set([centre])
    for (let l = L; l >= 1; l--) {
      const { kernel, dilation } = net.layers[l - 1] ?? { kernel: k, dilation: 1 }
      const step = dilation * (net.fields[l - 1]?.jump ?? 1)
      const next = new Set<number>()
      for (const q of level) {
        for (let tap = 0; tap < kernel; tap++) {
          const c = q + (tap - (kernel - 1) / 2) * step
          if (c < 0 || c > N - 1) continue
          segments.x.push(q, c, Number.NaN)
          segments.y.push(l, l - 1, Number.NaN)
          next.add(c)
        }
      }
      for (const c of next) {
        nodes.x.push(c)
        nodes.y.push(l - 1)
      }
      level = next
    }
    return { segments, nodes, touched: level.size }
  }, [net, centre, L])

  // The effective field: the gradient of output unit `index` with respect to every input (a one-hot pullback).
  const gradient = useMemo(() => {
    const unit = new Float64Array(net.outputs)
    unit[index] = 1
    return toFlat(vjp(net.f, zeros([1, 1, N])).pullback(fromStorage(unit, [1, 1, net.outputs], 'float64')))
  }, [net, index])
  const positions = useMemo(() => Array.from({ length: N }, (_, i) => i), [])

  // Spread of the effective field: the standard deviation of |gradient| as a distribution over positions.
  const total = gradient.reduce((a, g) => a + Math.abs(g), 0)
  const mu = gradient.reduce((a, g, i) => a + Math.abs(g) * i, 0) / total
  const sd = Math.sqrt(gradient.reduce((a, g, i) => a + Math.abs(g) * (i - mu) ** 2, 0) / total)
  const lo = centre - (top.size - 1) / 2
  const hi = centre + (top.size - 1) / 2

  // The gradient's range, held so the dashed field limits span the plot.
  const gRange = useMemo((): [number, number] => {
    const gLo = Math.min(0, ...gradient)
    const gHi = Math.max(0, ...gradient)
    const gPad = 0.05 * (gHi - gLo || 1)
    return [gLo - gPad, gHi + gPad]
  }, [gradient])

  const buildTree = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ ...tree.segments, colour: t.muted, width: 1 }]),
          points([{ ...tree.nodes, size: 4, colour: t.tab0, name: 'units the output depends on' }]),
        ],
        {
          figure: fig,
          x: { label: 'input position', limits: [-0.5, N - 0.5] },
          y: { label: 'layer', limits: [-0.4, L + 0.4], ticks: { interval: 1 } },
          legend: false,
        },
      ),
    [tree, t, L],
  )
  const buildField = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { x: positions, y: gradient, step: 'middle', area: 0.85, colour: t.tab0, width: 1, name: 'gradient' },
          ]),
          lines([
            { x: [lo, lo], y: gRange, colour: t.fg, dash: 'dashed', width: 1 },
            { x: [hi, hi], y: gRange, colour: t.fg, dash: 'dashed', width: 1 },
          ]),
          points([
            {
              x: [lo, hi],
              y: [gRange[1], gRange[1]],
              symbol: 'none',
              labels: ['field start', 'field end'],
              labelPosition: 'bottom',
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'input position', limits: [-0.5, N - 0.5] },
          y: { label: '∂ output / ∂ input', limits: gRange },
          legend: false,
        },
      ),
    [positions, gradient, lo, hi, t, gRange],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Receptive field of a stack of convolutions"
      caption="Top: every connection from one output unit (layer $L$) down to the input (layer 0) in a stack of one-dimensional convolutions with same padding. Bottom: the unit's effective receptive field, the gradient of the unit with respect to each input value, with the theoretical field marked by the two dashed lines. Drag the output unit along the top row. Compare the stacks at four layers: plain layers see 9 inputs; stride 2 and dilations 1, 2, 4, 8 both see 31, but the dilated stack keeps one output per input position. Dilation 2 in every layer reaches only every other input, and dilations 1, 2, 3 fill the gaps. With uniform weights the effective field is a bell much narrower than the theoretical one."
      controls={
        <>
          <Select
            label="stack"
            value={values.pattern}
            options={[
              { value: 'plain' as const, label: 'plain: stride 1, dilation 1' },
              { value: 'strided' as const, label: 'stride 2 in every layer' },
              { value: 'dilated' as const, label: 'dilation 1, 2, 4, 8, …' },
              { value: 'gridding' as const, label: 'dilation 2 in every layer' },
              { value: 'hybrid' as const, label: 'dilation 1, 2, 3, 1, 2, 3' },
            ]}
            onChange={(v) => set({ pattern: v })}
          />
          <NumberField label="layers $L$" value={L} onChange={(v) => set({ layers: v })} min={1} max={6} integer />
          <Choice
            label="kernel $k$"
            value={values.kernel}
            options={[
              { value: '3' as const, label: '3 taps' },
              { value: '5' as const, label: '5 taps' },
            ]}
            onChange={(v) => set({ kernel: v })}
          />
          <Choice
            label="weights"
            value={values.weights}
            options={[
              { value: 'uniform' as const, label: 'uniform, 1/k each' },
              { value: 'random' as const, label: 'random (seeded)' },
            ]}
            onChange={(v) => set({ weights: v })}
          />
        </>
      }
      readouts={[
        { label: 'theoretical field r', value: `${top.size} inputs` },
        { label: 'inputs reached', value: `${tree.touched} of ${top.size}` },
        { label: 'effective field, ±2 standard deviations', value: `${formatNumber(4 * sd)} inputs` },
        { label: 'weights per channel pair', value: `${L} × ${k} = ${L * k}` },
        { label: 'output length', value: `${net.outputs} (input ${N}, jump ${top.jump})` },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 230}
        narrowAspect={350 / 230}
        build={buildTree}
        overlay={
          <DraggableLine
            colour={t.tab1}
            axis="x"
            value={centre}
            onChange={(x) => set({ unit: Math.min(N - 1, Math.max(0, Math.round(x))) })}
            min={0}
            max={N - 1}
            step={1}
            label="output unit"
          />
        }
      />
      <div className="mt-3">
        <ResponsiveChart aspect={720 / 200} narrowAspect={350 / 200} build={buildField} />
      </div>
    </FigureFrame>
  )
}
