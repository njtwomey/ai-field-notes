import { useMemo } from 'react'
import { cartesian, type Layer, points, polygons } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { convolve, padArray } from 'omai-engine/numerics/convolution'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item, matmul, mean, tensor, take, toFlat } from 'omai-engine/tensor'
import { relu } from 'omai-engine/nn'

/** Signal length, as in the worked example. */
const N = 6
const WORKED = [1, 3, 0, 2, 0, 0]
const POSITIONS = Array.from({ length: N }, (_, i) => i)

type Action = 'shift' | 'reflect' | 'permute'
type KernelName = 'difference' | 'smoothing' | 'random'
/** Kernel taps a_0, a_1, ... and the tap that sits at the output position (its origin). */
const KERNELS: Record<KernelName, { taps: number[]; origin: number }> = {
  difference: { taps: [1, -1], origin: 0 },
  smoothing: { taps: [1, 2, 1], origin: 1 },
  random: { taps: [0.6, 1, -0.8], origin: 1 },
}

/** A fixed dense layer: a 6 × 6 matrix of seeded normals scaled by 1/√6. */
const DENSE = new Generator(keyFromPath(0, 'symmetry/dense', 'w')).normal([N, N], 0, 1 / Math.sqrt(N))

/** Circular convolution y_i = Σ_u a_u x_{(i − u + origin) mod n}: wrap padding, then a valid convolution. */
function circularConvolution(x: number[], kernel: { taps: number[]; origin: number }): number[] {
  const k = kernel.taps.length
  const padded = padArray(tensor(x), [[k - 1 - kernel.origin, kernel.origin]], 'wrap')
  return Array.from(toFlat(convolve(padded, kernel.taps, 'valid')))
}

/** The index map of the group element: (g·x)_i = x_{source[i]}. */
function sourceIndices(action: Action, amount: number, seed: number): number[] {
  if (action === 'shift') return POSITIONS.map((i) => (((i - amount) % N) + N) % N)
  if (action === 'reflect') return POSITIONS.map((i) => (N - i) % N)
  return Array.from(toFlat(new Generator(keyFromPath(0, 'symmetry/permutation', seed)).permutation(N)))
}

const act = (src: number[], x: number[]) => Array.from(toFlat(take(tensor(x), src)))
const dense = (x: number[]) => Array.from(toFlat(matmul(DENSE, tensor(x))))
const rectify = (x: number[]) => Array.from(toFlat(relu(tensor(x))))
/** The permutation-equivariant layer y = x − mean(x)·1 (a = 1, b = −1 in a·x + b·mean(x)·1). */
const centre = (x: number[]) => {
  const m = item(mean(tensor(x)))
  return x.map((v) => v - m)
}
const total = (x: number[]) => x.reduce((s, v) => s + v, 0)
const gap = (a: number[], b: number[]) => Math.max(...a.map((v, i) => Math.abs(v - b[i])))

const ACTIONS: { value: Action; label: string }[] = [
  { value: 'shift', label: 'cyclic shift' },
  { value: 'reflect', label: 'reflection $i \\to -i$' },
  { value: 'permute', label: 'random permutation' },
]
const KERNEL_OPTIONS: { value: KernelName; label: string }[] = [
  { value: 'difference', label: 'difference (1, −1)' },
  { value: 'smoothing', label: 'symmetric (1, 2, 1)' },
  { value: 'random', label: 'asymmetric (0.6, 1, −0.8)' },
]

/** Signed bars of half-width w at positions xs, drawn as rectangles from 0 (one legend name for all). */
const signedBars = (name: string, xs: readonly number[], ys: readonly number[], colour: string, w = 0.35): Layer =>
  polygons(
    xs.map((x, i) => ({
      name,
      colour,
      opacity: 1,
      edges: false,
      points: [
        [x - w, 0],
        [x + w, 0],
        [x + w, ys[i]],
        [x - w, ys[i]],
      ] as [number, number][],
    })),
  )

/** Limits that hold every value and 0, padded by 10%. */
const limitsOf = (vs: readonly number[]): [number, number] => {
  const lo = Math.min(0, ...vs)
  const hi = Math.max(0, ...vs)
  const pad = 0.1 * (hi - lo || 1)
  return [lo - pad, hi + pad]
}

/**
 * Which layers commute with a transformation of a length-6 cyclic signal: for each layer, the output on the
 * transformed input against the transformed output on the original input.
 */
export function EquivarianceCheck() {
  const { values: state, set } = useParams({
    action: 'shift' as Action,
    amount: 1,
    perm: 1,
    kernel: 'difference' as KernelName,
    signal: 0,
  })
  const { action, amount, perm, kernel, signal } = state
  const t = useTokens()

  const r = useMemo(() => {
    const x =
      signal === 0 ? WORKED : Array.from(toFlat(new Generator(keyFromPath(0, 'symmetry/signal', signal)).normal([N])))
    const src = sourceIndices(action, amount, perm)
    const gx = act(src, x)
    const conv = (v: number[]) => circularConvolution(v, KERNELS[kernel])
    const layers = [
      { name: 'circular convolution', f: conv, slot: 0 },
      { name: 'dense layer', f: dense, slot: 1 },
      { name: 'ReLU after the convolution', f: (v: number[]) => rectify(conv(v)), slot: 0 },
      { name: '$x - \\mathrm{mean}(x)$ (Deep Sets layer)', f: centre, slot: 2 },
    ].map((l) => {
      const onTransformed = l.f(gx)
      const transformedOutput = act(src, l.f(x))
      return { ...l, onTransformed, transformedOutput, error: gap(onTransformed, transformedOutput) }
    })
    const invariant = [
      { name: 'sum ∘ ReLU ∘ conv', f: (v: number[]) => total(rectify(conv(v))) },
      { name: 'sum ∘ dense', f: (v: number[]) => total(dense(v)) },
    ].map((l) => ({ name: l.name, before: l.f(x), after: l.f(gx) }))
    return { x, gx, src, layers, invariant }
  }, [action, amount, perm, kernel, signal])

  const slots = [t.tab0, t.tab1, t.tab2]
  const positionAxis = { label: 'position $i$', limits: [-0.6, N - 0.4] as [number, number], ticks: { interval: 1 } }
  const panel = (title: string, layers: Layer[], ys: readonly number[], yLabel: string) => (fig: Figure) =>
    cartesian(layers, {
      figure: fig,
      title,
      legend: false,
      x: positionAxis,
      y: { label: yLabel, limits: limitsOf(ys) },
    })
  const dots = (name: string, y: readonly number[]) =>
    points([{ name, x: POSITIONS, y, colour: t.fg, symbol: 'diamond', size: 9 }])
  const panels = [
    panel(
      'input',
      [signedBars('$g \\cdot x$', POSITIONS, r.gx, t.muted), dots('$x$', r.x)],
      [...r.x, ...r.gx],
      'value',
    ),
    ...r.layers.map((l) =>
      panel(
        l.name,
        [
          signedBars('$f(g \\cdot x)$', POSITIONS, l.onTransformed, slots[l.slot]),
          dots('$g \\cdot f(x)$', l.transformedOutput),
        ],
        [...l.onTransformed, ...l.transformedOutput],
        'output',
      ),
    ),
    (fig: Figure) =>
      cartesian(
        [
          signedBars(
            'on $x$',
            [-0.2, 0.8],
            r.invariant.map((v) => v.before),
            t.muted,
            0.175,
          ),
          signedBars(
            'on $g \\cdot x$',
            [0.2, 1.2],
            r.invariant.map((v) => v.after),
            t.tab0,
            0.175,
          ),
        ],
        {
          figure: fig,
          title: 'sum: ReLU $\\circ$ conv (left), dense (right)',
          legend: false,
          x: { limits: [-0.6, 1.6], ticks: { interval: 1 } },
          y: { label: 'readout', limits: limitsOf(r.invariant.flatMap((v) => [v.before, v.after])) },
        },
      ),
  ]

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Which layers commute with the transformation"
      controls={
        <>
          <Select label="transformation g" value={action} options={ACTIONS} onChange={(v) => set({ action: v })} />
          {action === 'shift' && (
            <NumberField
              label="shift (positions)"
              value={amount}
              onChange={(v) => set({ amount: v })}
              min={0}
              max={N - 1}
              step={1}
              integer
            />
          )}
          {action === 'permute' && (
            <NumberField
              label="permutation seed"
              value={perm}
              onChange={(v) => set({ perm: v })}
              min={1}
              max={999}
              step={1}
              integer
            />
          )}
          <Select
            label="convolution kernel"
            value={kernel}
            options={KERNEL_OPTIONS}
            onChange={(v) => set({ kernel: v })}
          />
          <NumberField
            label="signal (0 = worked example, else a seed)"
            value={signal}
            onChange={(v) => set({ signal: v })}
            min={0}
            max={999}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        ...r.layers.map((l) => ({
          label: `${l.name}: $\\max |f(g \\cdot x) - g \\cdot f(x)|$`,
          value: formatNumber(l.error),
        })),
        { label: '$g$ as an index map: $(g \\cdot x)_i = x$ at', value: r.src.join(', ') },
      ]}
      caption={`A cyclic signal of length ${N} goes through four layers. For each layer, the bars are $f(g \\cdot x)$, the output on the transformed input, and the ink diamonds are $g \\cdot f(x)$, the transformed output on the original input. Bars on diamonds mean $f$ commutes with $g$. Circular convolution commutes with every cyclic shift, with reflection only for the symmetric kernel, and with a general permutation for no kernel. The dense layer commutes with none. A ReLU after the convolution inherits whatever the convolution has. The layer $x - \\mathrm{mean}(x)$ commutes with every permutation, so with shifts and reflections too. The bottom-right panel sums the outputs over positions: the sum after an equivariant layer does not change under $g$, and the sum after the dense layer does. Change the transformation, the shift, the kernel or the signal.`}
    >
      <div className="grid grid-cols-1 gap-3 md:grid-cols-3">
        {panels.map((build, k) => (
          <ResponsiveChart key={k} className="min-w-0" aspect={240 / 170} build={build} />
        ))}
      </div>
    </FigureFrame>
  )
}
