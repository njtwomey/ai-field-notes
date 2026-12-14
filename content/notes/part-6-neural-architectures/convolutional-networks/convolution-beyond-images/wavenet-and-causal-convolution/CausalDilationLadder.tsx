import { useCallback, useMemo, useState } from 'react'
import { cartesian, histogram, lines, points } from 'omai-render/charts'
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
import { conv1d, receptiveFieldSize } from 'omai-engine/nn'
import { fromStorage, full, pad, toFlat, type Value } from 'omai-engine/tensor'

/** Sequence length: positions 0 … N − 1. */
const N = 128

type Schedule = 'doubling' | 'plain' | 'constant' | 'blocks' | 'quadrupling'
type Padding = 'causal' | 'centred'
type Layer = { kernel: number; dilation: number; lo: number; hi: number }

const SCHEDULES: { value: Schedule; label: string }[] = [
  { value: 'doubling', label: 'dilation 1, 2, 4, 8, …' },
  { value: 'plain', label: 'dilation 1 in every layer' },
  { value: 'constant', label: 'dilation 2 in every layer' },
  { value: 'blocks', label: 'dilation 1, 2, 4, repeated' },
  { value: 'quadrupling', label: 'dilation 1, 4, 16, …' },
]

const KERNELS: { value: 2 | 3; label: string }[] = [
  { value: 2, label: '2 taps (WaveNet)' },
  { value: 3, label: '3 taps' },
]
const PADDINGS: { value: Padding; label: string }[] = [
  { value: 'causal', label: 'causal: all padding on the left' },
  { value: 'centred', label: 'centred ("same")' },
]
const POSITIONS = Array.from({ length: N }, (_, i) => i)
const BAR_BINS = POSITIONS.flatMap((i) => [i - 0.5, i + 0.5])

/** The largest value seen since `key` last changed: an axis that grows but does not shrink while dragging. */
function useHeldTop(peak: number, key: string): number {
  const [held, setHeld] = useState({ key, top: peak })
  if (held.key !== key) {
    setHeld({ key, top: peak })
    return peak
  }
  if (peak > held.top) setHeld({ key, top: peak })
  return Math.max(held.top, peak)
}

const dilationOf = (s: Schedule, l: number) =>
  s === 'doubling' ? 2 ** l : s === 'constant' ? 2 : s === 'blocks' ? 2 ** (l % 3) : s === 'quadrupling' ? 4 ** l : 1

/**
 * The stack: L layers of k taps. Causal padding puts all (k − 1)d zeros before the sequence, so output t reads inputs
 * t − (k − 1)d … t; centred padding splits them, ⌊(k − 1)d/2⌋ before and the rest after, as PyTorch's "same" padding does.
 */
function stack(schedule: Schedule, padding: Padding, L: number, k: number): Layer[] {
  return Array.from({ length: L }, (_, l) => {
    const dilation = dilationOf(schedule, l)
    const span = (k - 1) * dilation
    const lo = padding === 'causal' ? span : Math.floor(span / 2)
    return { kernel: k, dilation, lo, hi: span - lo }
  })
}

/**
 * A stack of dilated one-dimensional convolutions drawn as the tree of connections from one output unit down to the
 * input, with a causality check: one input is perturbed and the change in every output is shown.
 */
export function CausalDilationLadder() {
  const tk = useTokens()
  const { values, set } = useParams({
    schedule: 'doubling' as Schedule,
    layers: 4,
    kernel: 2 as 2 | 3,
    padding: 'causal' as Padding,
    unit: 100,
    probe: 70,
  })
  const { schedule, padding, kernel: k, layers: L } = values
  const t = Math.round(values.unit)
  const q = Math.round(values.probe)

  const net = useMemo(() => {
    const layers = stack(schedule, padding, L, k)
    const size = receptiveFieldSize(layers.map((l) => ({ kernel: l.kernel, dilation: l.dilation })))
    const w = full([1, 1, k], 1 / k)
    const f = (x: Value) =>
      layers.reduce<Value>(
        (h, l) =>
          conv1d(
            pad(h, [
              [0, 0],
              [0, 0],
              [l.lo, l.hi],
            ]),
            w,
            { dilation: l.dilation },
          ),
        x,
      )
    return { layers, size, f }
  }, [schedule, padding, L, k])

  // Every connection from output unit t down to the input: layer l reads layer l − 1 at t − lo + i d.
  const tree = useMemo(() => {
    // Connections as one polyline broken by NaN: from (p, l) to (c, l − 1).
    const segments: { x: number[]; y: number[] } = { x: [], y: [] }
    const nodes = { x: [t], y: [L] }
    let level = new Set([t])
    for (let l = L; l >= 1; l--) {
      const { kernel, dilation, lo } = net.layers[l - 1]
      const next = new Set<number>()
      for (const p of level) {
        for (let i = 0; i < kernel; i++) {
          const c = p - lo + i * dilation
          if (c < 0 || c > N - 1) continue
          segments.x.push(p, c, Number.NaN)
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
    const reached = [...level]
    return { segments, nodes, reached: reached.length, latest: Math.max(...reached), earliest: Math.min(...reached) }
  }, [net, t, L])

  // The causality check: the change in every output when input q is raised by 1 (the stack is linear).
  const change = useMemo(() => {
    const e = new Float64Array(N)
    e[q] = 1
    return toFlat(net.f(fromStorage(e, [1, 1, N], 'float64')))
  }, [net, q])
  const changed = change.map((v, i) => (Math.abs(v) > 1e-12 ? i : -1)).filter((i) => i >= 0)
  const leaks = changed.filter((i) => i < q).length
  const cache = net.layers.reduce((a, l) => a + (l.kernel - 1) * l.dilation, 0)

  const top = useHeldTop(Math.max(...change), `${schedule}-${L}-${k}`) * 1.1

  const buildTree = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ x: tree.segments.x, y: tree.segments.y, colour: tk.muted, width: 1, opacity: 0.6 }]),
          points([{ name: 'units the output reads', x: tree.nodes.x, y: tree.nodes.y, colour: tk.tab0, size: 4 }]),
        ],
        {
          figure: fig,
          x: { label: 'time step', limits: [-0.5, N - 0.5] },
          y: { label: 'layer', limits: [-0.4, L + 0.4], ticks: { interval: 1 } },
        },
      ),
    [tk, tree, L],
  )

  const buildChange = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          histogram(POSITIONS, {
            bins: BAR_BINS,
            weights: change,
            name: 'change in output',
            colour: tk.tab1,
            opacity: 1,
          }),
          lines([{ x: [q, q], y: [0, top], colour: tk.fg, dash: 'dashed', width: 1 }]),
          points([{ x: [q], y: [top], symbol: 'none', labels: ['perturbed input'], labelOffset: [4, 8] }]),
        ],
        {
          figure: fig,
          x: { label: 'time step', limits: [-0.5, N - 0.5] },
          y: { label: 'change in output', limits: [0, top] },
        },
      ),
    [tk, change, q, top],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Dilated causal convolutions"
      controls={
        <>
          <Select label="dilations" value={schedule} options={SCHEDULES} onChange={(v) => set({ schedule: v })} />
          <NumberField
            label="layers $L$"
            value={L}
            onChange={(v) => set({ layers: v })}
            min={1}
            max={7}
            step={1}
            integer
          />
          <Choice label="kernel $k$" value={k} options={KERNELS} onChange={(v) => set({ kernel: v })} />
          <Choice label="padding" value={padding} options={PADDINGS} onChange={(v) => set({ padding: v })} />
        </>
      }
      caption="Top: every connection from one output unit (layer $L$) down to the input (layer 0) in a stack of one-dimensional convolutions. Drag the output unit along the top row. With 2 taps and dilations 1, 2, 4, 8 the unit reads exactly the 16 inputs ending at its own time step, each through one path; the receptive field doubles with every layer added. Dilation 1 in every layer grows the field by one step per layer, dilation 2 in every layer skips every other input, and dilations 1, 4, 16 with 2 taps leave gaps. Bottom: the change in every output when the input at the dashed line is raised by 1, with every tap weight $1/k$. Drag the perturbed input along the bottom row. With causal padding only outputs at or after the perturbed step change. Switch to centred padding, which splits the zeros between the two ends as PyTorch's 'same' padding does: outputs before the perturbed step change too, so a model trained this way reads the future."
      readouts={[
        { label: 'receptive field', value: `${net.size} steps` },
        { label: 'inputs the unit reads', value: `${tree.reached} of ${net.size}` },
        {
          label: 'latest input read',
          value: tree.latest > t ? `${tree.latest - t} steps after the unit` : 'the unit’s own step',
        },
        { label: 'earlier outputs changed by the perturbation', value: String(leaks) },
        { label: 'weights per channel pair', value: `${L} × ${k} = ${L * k}` },
        { label: 'activations cached per channel for generation', value: String(cache) },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 230}
        build={buildTree}
        overlay={
          <DraggableLine
            axis="x"
            value={t}
            onChange={(x) => set({ unit: Math.round(x) })}
            min={0}
            max={N - 1}
            step={1}
            label="output unit"
            colour={tk.tab0}
          />
        }
      />
      <div className="mt-3">
        <ResponsiveChart
          aspect={720 / 180}
          build={buildChange}
          overlay={
            <DraggableLine
              axis="x"
              value={q}
              onChange={(x) => set({ probe: Math.round(x) })}
              min={0}
              max={N - 1}
              step={1}
              label="perturbed input"
              colour={tk.tab2}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
