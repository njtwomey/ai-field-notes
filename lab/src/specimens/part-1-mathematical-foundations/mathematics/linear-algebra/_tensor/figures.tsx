import { grad } from 'omai-engine/autodiff'
import {
  add,
  arange,
  bind1,
  cos,
  definePrimitive,
  einsum,
  exp,
  item,
  linspace,
  logsumexp,
  matmul,
  max,
  mul,
  sigmoid,
  sin,
  slice,
  stridesOf,
  sub,
  sum,
  abs,
  toArray,
  toFlat,
  transpose,
  reshape,
  moveaxis,
  flip,
  tensor,
  type Tensor,
  type Value,
} from 'omai-engine/tensor'
import { useCallback, useMemo } from 'react'
import { cartesian, heatmap, histogram, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { live, tex } from 'omai-render/maths'
import { Equation, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'
import { formatValue } from '@lab/views/format'

/** The rows of a 2-D tensor as numbers. */
const rows2 = (t: Tensor): number[][] => toArray(t) as number[][]

/** A matrix drawn as cells (row 0 at the top), signed values on a diverging ramp centred on 0. */
function MatrixHeatmap({ z, title, label }: { z: number[][]; title?: string; label?: string }) {
  const m = z.length
  const n = z[0]?.length ?? 0
  const limit = Math.max(1e-12, ...z.flat().map(Math.abs))
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          heatmap([...z].reverse(), {
            x: [0, n - 1],
            y: [0, m - 1],
            smooth: 'cells',
            ramp: 'rdbu',
            centre: 0,
            range: [-limit, limit],
            label: label ?? 'value',
            cellText: (v, row, col) => `[${m - 1 - row}, ${col}] = ${formatValue(v)}`,
          }),
        ],
        {
          figure: fig,
          ...(title === undefined ? {} : { title }),
          x: { label: 'column', limits: [-0.5, n - 0.5] },
          y: { label: 'row', limits: [-0.5, m - 0.5], format: (v: number) => String(m - 1 - v) },
        },
      ),
    [z, m, n, limit, title, label],
  )
  return <ResponsiveChart aspect={Math.min(3, Math.max(0.8, (n + 4) / (m + 2)))} build={build} />
}

/** A small matrix as a table of its values. */
function ValueTable({ z }: { z: number[][] }) {
  return (
    <div className="overflow-x-auto">
      <table className="border-collapse font-mono text-xs tabular-nums">
        <tbody>
          {z.map((r, i) => (
            <tr key={i}>
              {r.map((v, j) => (
                <td key={j} className="border px-1.5 py-0.5 text-right">
                  {formatValue(v)}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

/** Broadcasting: a column [m, 1] and a row [1, n] combine into an m×n grid. */
export function BroadcastSpecimen() {
  const { values, set } = useParams({ m: 12, n: 20 })
  const { m, n } = values
  const grid = useMemo(() => {
    const y = reshape(linspace(-1, 1, m), [m, 1])
    const x = reshape(linspace(-2, 2, n), [1, n])
    return mul(sin(mul(3, x)), cos(mul(2, y))) as Tensor
  }, [m, n])
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="sin(3x) cos(2y)"
      purpose="A column of shape [m, 1] times a row of shape [1, n] is an [m, n] grid: each operand is repeated along its size-1 axis."
      controls={
        <div className="flex flex-wrap items-end gap-3">
          <NumberField label="rows m" value={m} onChange={(v) => set({ m: v })} min={2} max={30} step={1} integer />
          <NumberField label="columns n" value={n} onChange={(v) => set({ n: v })} min={2} max={40} step={1} integer />
        </div>
      }
      readouts={[{ label: 'shape', value: `[${m}, 1] ⊙ [1, ${n}] → [${grid.shape.join(', ')}]` }]}
      caption="sin(3x) · cos(2y) with x of shape [1, n] on [−2, 2] and y of shape [m, 1] on [−1, 1], by omai-engine's broadcasting mul."
    >
      <MatrixHeatmap z={rows2(grid)} />
    </FigureFrame>
  )
}

type View = 'base' | 'slice' | 'transpose' | 'reversed' | 'rank3'
const VIEWS: { value: View; label: string }[] = [
  { value: 'base', label: 'base' },
  { value: 'slice', label: '[1:5, ::2]' },
  { value: 'transpose', label: 'transpose' },
  { value: 'reversed', label: '[::-1, ::-1]' },
  { value: 'rank3', label: 'reshape [2,3,8], swap axes 0, 1' },
]

/** Slicing, transposing and permuting arange(48) reshaped to [6, 8]: shapes and row-major strides. */
export function ViewsSpecimen() {
  const { values, set } = useParams({ view: 'slice' as View })
  const which = values.view
  const base = useMemo(() => reshape(arange(48), [6, 8]) as Tensor, [])
  const shown = useMemo((): Tensor => {
    if (which === 'base') return base
    if (which === 'slice') return slice(base, [1, undefined], [5, undefined], [1, 2]) as Tensor
    if (which === 'transpose') return transpose(base) as Tensor
    if (which === 'reversed') return flip(base, [0, 1]) as Tensor
    return moveaxis(reshape(base, [2, 3, 8]), 0, 1) as Tensor
  }, [base, which])
  // A rank-3 result is shown one [3, 8]… slab per leading index, stacked.
  const table = useMemo(() => {
    if (shown.shape.length === 2) return rows2(shown)
    return (toArray(shown) as number[][][]).flat()
  }, [shown])
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Slices and transposes of arange(48) reshaped to [6, 8]"
      purpose="A slice, transpose or axis swap reads the same 48 numbers with another shape; in omai-engine the result is a new contiguous tensor, with row-major strides for its own shape."
      controls={<Select label="view" value={which} options={VIEWS} onChange={(v) => set({ view: v })} />}
      readouts={[
        { label: 'shape', value: `[${shown.shape.join(', ')}]` },
        { label: 'row-major strides', value: `[${stridesOf(shown.shape).join(', ')}]` },
        { label: 'shares data with base', value: shown.data === base.data ? 'yes' : 'no (copied)' },
      ]}
      caption="omai-engine's slice (with a step), transpose, flip and moveaxis. Element (i, j) of a row-major [m, n] tensor sits at i·n + j in its data. Unlike numpy, omai-engine tensors are contiguous: each operation returns a new tensor (shares data: no), so the strides are always the row-major ones of the result's shape. A rank-3 result is listed as its [3, 8] slabs, one under the other."
    >
      <ValueTable z={table} />
    </FigureFrame>
  )
}

const INDEX = ['x₁', 'x₂', 'x₃', 'x₄', 'x₅', 'x₆', 'x₇']

/** logsumexp against the naive log Σ exp, which overflows once the values pass about 709. */
export function LogSumExpSpecimen() {
  const t = useTokens()
  const { values, set } = useParams({ shift: 750 })
  const shift = values.shift
  const x = useMemo(() => add(linspace(-3, 3, 7), shift) as Tensor, [shift])
  const stable = item(logsumexp(x))
  const naive = Math.log(item(sum(exp(x))))
  const m = item(max(x))
  const p = useMemo(() => toFlat(exp(sub(x, stable)) as Tensor), [x, stable])
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          histogram(
            p.map((_, i) => i),
            {
              bins: p.flatMap((_, i) => [i - 0.35, i + 0.35]),
              weights: p,
              name: 'softmax',
              colour: t.tab0,
              opacity: 1,
            },
          ),
        ],
        {
          figure: fig,
          x: { label: 'entry', limits: [-0.5, 6.5], format: (v: number) => INDEX[v] ?? '' },
          y: { label: 'softmax', limits: [0, 1] },
          legend: false,
        },
      ),
    [p, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="softmax = exp(x − logsumexp x)"
      purpose="Subtracting the maximum before exponentiating keeps logsumexp finite where log Σ exp overflows; softmax is unchanged by the shift."
      controls={
        <div className="flex w-full flex-col gap-3">
          <Equation>
            {tex`\log \sum_i e^{x_i} = m + \log \sum_i e^{x_i - m} = ${live(m, { digits: 4 })} + ${live(stable - m, { digits: 4 })} = ${live(stable, { digits: 6, strong: true })}`}
          </Equation>
          <NumberField
            label="shift c (values c − 3 … c + 3)"
            value={shift}
            onChange={(v) => set({ shift: v })}
            min={-800}
            max={800}
            step={10}
          />
        </div>
      }
      readouts={[
        { label: 'logsumexp', value: formatValue(stable) },
        { label: 'log Σ exp (naive)', value: formatValue(naive) },
      ]}
      caption="omai-engine's logsumexp. With the default shift the values pass 709, exp overflows to ∞ and the naive form returns ∞; logsumexp subtracts m = max x first, so every exponent is at most 0. Move the shift: the bars never change, because softmax depends only on the differences x_i − x_j."
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.3} build={build} />
    </FigureFrame>
  )
}

/** einsum and batched matmul agree; the batch axis broadcasts. */
export function EinsumSpecimen() {
  const { batched, check } = useMemo(() => {
    const a = reshape(sin(arange(2 * 4 * 3)), [2, 4, 3])
    const b = reshape(cos(arange(3 * 5)), [3, 5])
    const viaMatmul = matmul(a, b)
    const viaEinsum = einsum('bij,jk->bik', a, b) as Tensor
    return { batched: toArray(viaEinsum) as number[][][], check: item(max(abs(sub(viaMatmul, viaEinsum)))) }
  }, [])
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="einsum('bij,jk->bik', a, b)"
      purpose="einsum sums over the index j that is missing from the output; with a batch index b it equals matmul broadcasting b over the [3, 5] matrix."
      readouts={[{ label: 'max |matmul − einsum|', value: formatValue(check) }]}
      caption="a has shape [2, 4, 3], b has shape [3, 5]; the result has shape [2, 4, 5], one [4, 5] matrix per batch entry (b = 0 left, b = 1 right), by omai-engine's einsum."
    >
      <div className="grid w-full grid-cols-1 gap-2 md:grid-cols-2">
        {batched.map((z, i) => (
          <div key={i} className="min-w-0">
            <MatrixHeatmap z={z} title={`b = ${i}`} />
          </div>
        ))}
      </div>
    </FigureFrame>
  )
}

// One scalar rule and one derivative written with operations, so softplus is differentiable to any order.
const SOFTPLUS = definePrimitive<null>({
  name: 'lab/softplus',
  abstractEval: (inputs) => inputs.slice(0, 1),
  impl: (inputs) =>
    inputs
      .slice(0, 1)
      .map((x) => x.backend.map(x, (v) => Math.max(v, 0) + Math.log1p(Math.exp(-Math.abs(v))), x.dtype)),
  jvp: (primals, tangents) => [tangents[0] == null ? null : mul(tangents[0], sigmoid(primals[0] ?? 0))],
  vjp: (cotangents, inputs) => [cotangents[0] == null ? null : mul(cotangents[0], sigmoid(inputs[0] ?? 0))],
})
/** Numbers are wrapped as 0-d tensors before the primitive sees them. */
const softplus = (x: Value): Value => bind1(SOFTPLUS, [typeof x === 'number' ? tensor(x) : x], null)
const dSoftplus = grad((x: Value) => softplus(x))

/** A primitive defined once works on numbers and tensors alike. */
export function PrimitiveSpecimen() {
  const t = useTokens()
  const x = useMemo(() => linspace(-6, 6, 241), [])
  const y = useMemo(() => toFlat(softplus(x) as Tensor), [x])
  const xs = useMemo(() => toFlat(x), [x])
  const dy = useMemo(() => xs.map((v) => item(dSoftplus(tensor(v)))), [xs])
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'softplus(x)', x: xs, y, colour: t.tab0 },
            { name: 'grad softplus = σ(x)', x: xs, y: dy, colour: t.tab1, dash: 'dashed' },
          ]),
        ],
        { figure: fig, x: { label: 'x' }, y: { label: 'value' } },
      ),
    [xs, y, dy, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="softplus on a tensor"
      purpose="One scalar rule and its derivative define softplus once: it maps a number to a number, a tensor to a tensor, and grad differentiates it."
      readouts={[
        { label: 'softplus(0)', value: formatValue(item(softplus(tensor(0)))) },
        { label: 'softplus(tensor) shape', value: `[${(softplus(x) as Tensor).shape.join(', ')}]` },
        { label: 'grad(softplus)(0)', value: formatValue(item(dSoftplus(tensor(0)))) },
      ]}
      caption="softplus written as an omai-engine primitive (definePrimitive: a kernel plus jvp and vjp rules written with operations) and applied with bind1. The curve is softplus applied once to a tensor of 241 points; its derivative is grad of the same function, evaluated point by point, which is the declared derivative σ(x)."
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.3} build={build} />
    </FigureFrame>
  )
}
