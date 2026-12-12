import { useCallback, useMemo, useState } from 'react'
import { isTensor, toFlat, type Tensor } from 'omai-engine/tensor'
import { bars, cartesian, heatmap, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { Controls, NumberField, ResponsiveChart, Select, useTokens } from 'omai-render/react'
import { formatValue } from './format'
import { registerKind, registerView } from './registry'

export type TensorMode = 'chart' | 'table'

/** The view choice, for a `Select` in a figure's controls. */
export const TENSOR_MODES = (rank: number) =>
  [
    { value: 'chart' as TensorMode, label: rank === 1 ? 'plot' : 'heatmap' },
    { value: 'table' as TensorMode, label: 'table' },
  ] as const

/** Most cells a table shows before truncating. */
const TABLE_LIMIT = 400

/** Width over height of a chart (aifn's default plot height of 280 px at 720 px wide). */
const ASPECT = 720 / 280

/** The number of elements of a shape. */
const sizeOf = (shape: readonly number[]) => shape.reduce((a, b) => a * b, 1)

/** A flat row-major block of m × n values as rows. */
function rowsOf(flat: ArrayLike<number>, offset: number, m: number, n: number): number[][] {
  return Array.from({ length: m }, (_, i) =>
    Array.from({ length: n }, (_, j) => flat[offset + i * n + j] ?? Number.NaN),
  )
}

/**
 * A heatmap of a matrix with row 0 at the top (an inverted row axis), drawn as blocky cells: a diverging ramp centred on
 * zero when the values change sign, else the sequential one. Hovering a cell shows its row, column and value.
 */
function MatrixHeatmap({ rows, aspect }: { rows: number[][]; aspect?: number }) {
  const m = rows.length
  const n = rows[0]?.length ?? 0
  const { range, signed } = useMemo(() => {
    let lo = Infinity
    let hi = -Infinity
    for (const r of rows) for (const v of r) if (Number.isFinite(v)) [lo, hi] = [Math.min(lo, v), Math.max(hi, v)]
    const signed = lo < 0 && hi > 0
    const bound = Math.max(Math.abs(lo), Math.abs(hi)) || 1
    return {
      range: (signed ? [-bound, bound] : [lo === Infinity ? 0 : lo, hi === -Infinity ? 1 : hi]) as [number, number],
      signed,
    }
  }, [rows])
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          heatmap(rows, {
            x: Array.from({ length: n }, (_, j) => j),
            y: Array.from({ length: m }, (_, i) => i),
            smooth: 'cells',
            range,
            ...(signed ? { centre: 0 } : {}),
            label: 'value',
            cellText: (v, r, c) => `row ${r}, column ${c}: ${formatValue(v)}`,
          }),
        ],
        { figure: fig, legend: false, x: { label: 'column' }, y: { label: 'row', inverse: true } },
      ),
    [rows, m, n, range, signed],
  )
  const shape = aspect ?? Math.min(ASPECT, Math.max(0.9, (1.15 * n) / Math.max(1, m)))
  return <ResponsiveChart aspect={shape} build={build} />
}

/** A vector against its index: bars for up to 32 values, else a line. */
function VectorChart({ values, name, aspect }: { values: number[]; name: string; aspect?: number }) {
  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      values.length <= 32
        ? cartesian(
            [
              bars(
                values.map((_, i) => String(i)),
                [{ name, values, colour: t.tab0 }],
              ),
            ],
            {
              figure: fig,
              legend: false,
              x: { label: 'index' },
              y: { label: 'value' },
            },
          )
        : cartesian([lines([{ name, x: values.map((_, i) => i), y: values, colour: t.tab0 }])], {
            figure: fig,
            legend: false,
            x: { label: 'index' },
            y: { label: 'value' },
          }),
    [values, name, t],
  )
  return <ResponsiveChart aspect={aspect ?? ASPECT} build={build} />
}

function ValueTable({ rows }: { rows: number[][] }) {
  const cells = rows.length * (rows[0]?.length ?? 0)
  const shown =
    cells > TABLE_LIMIT ? rows.slice(0, Math.max(1, Math.floor(TABLE_LIMIT / (rows[0]?.length || 1)))) : rows
  return (
    <div className="space-y-1 overflow-auto">
      <table className="w-full font-mono text-xs">
        <tbody>
          {shown.map((r, i) => (
            <tr key={i} className="border-b last:border-0">
              {r.map((v, j) => (
                <td key={j} className="px-2 py-1 text-right whitespace-nowrap tabular-nums">
                  {formatValue(v)}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
      {shown.length < rows.length && (
        <p className="text-xs text-muted-foreground">
          Showing {shown.length} of {rows.length} rows.
        </p>
      )}
    </div>
  )
}

/** Shape, dtype and size of a tensor, in one muted line. */
export function TensorMeta({ tensor, name }: { tensor: Tensor; name?: string }) {
  return (
    <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-muted-foreground">
      {name && <span className="font-medium text-foreground">{name}</span>}
      <span>shape [{tensor.shape.join(', ')}]</span>
      <span>{tensor.dtype}</span>
      <span>{sizeOf(tensor.shape)} elements</span>
    </div>
  )
}

export type TensorPanelProps = {
  /** An omai-engine tensor. */
  tensor: Tensor
  /** A name shown above the panel, e.g. "L". */
  name?: string
  mode?: TensorMode
  /** Width over height of the chart (default 720/280 for a vector, the matrix's shape for a heatmap). */
  aspect?: number
}

/**
 * The body of a tensor view (several can sit side by side, e.g. a matrix and its factors): a number for rank 0, a line
 * (or bars, for up to 32 values) for rank 1, a heatmap for rank 2 (diverging when values change sign), and a heatmap of
 * the last two axes with a field over the leading ones for higher ranks; or a table.
 */
export function TensorPanel({ tensor, name, mode = 'chart', aspect }: TensorPanelProps) {
  const [lead, setLead] = useState(0)
  const rank = tensor.shape.length
  const leading = rank > 2 ? sizeOf(tensor.shape.slice(0, -2)) : 1
  const index = Math.min(lead, leading - 1)
  const rows = useMemo(() => {
    const flat = toFlat(tensor)
    if (rank <= 1) return [flat]
    const m = tensor.shape[rank - 2] ?? 0
    const n = tensor.shape[rank - 1] ?? 0
    // The leading axes in row-major order: the index-th matrix is the index-th block of m × n values.
    return rowsOf(flat, index * m * n, m, n)
  }, [tensor, rank, index])
  const values = rows[0] ?? []

  return (
    <div className="flex min-w-0 flex-col gap-2">
      <TensorMeta tensor={tensor} name={name} />
      {rank > 2 && (
        <NumberField
          label={`matrix of leading axes [${tensor.shape.slice(0, -2).join(', ')}]`}
          value={index}
          onChange={setLead}
          min={0}
          max={leading - 1}
          integer
        />
      )}
      {rank === 0 ? (
        <div className="font-mono text-2xl">{formatValue(values[0])}</div>
      ) : mode === 'table' ? (
        <ValueTable rows={rows} />
      ) : rank === 1 ? (
        <VectorChart values={values} name={name ?? 'value'} aspect={aspect} />
      ) : (
        <MatrixHeatmap rows={rows} aspect={aspect} />
      )}
    </div>
  )
}

export type TensorModePanelProps = {
  tensor: Tensor
  /** Start with the table instead of the chart. */
  initialMode?: TensorMode
}

/** A `TensorPanel` with its chart / table choice in a control row above it. */
export function TensorModePanel({ tensor, initialMode = 'chart' }: TensorModePanelProps) {
  const [mode, setMode] = useState<TensorMode>(initialMode)
  const rank = tensor.shape.length
  return (
    <div className="flex min-w-0 flex-col gap-3">
      {rank > 0 && (
        <Controls>
          <Select label="view" value={mode} onChange={setMode} options={TENSOR_MODES(rank)} />
        </Controls>
      )}
      <TensorPanel tensor={tensor} mode={mode} />
    </div>
  )
}

registerKind('tensor', isTensor)
registerView<Tensor>({
  key: 'tensor/values',
  kind: 'tensor',
  description: 'A tensor as a plot (rank 1), a heatmap (rank 2, leading axes on a field) or a table of values.',
  title: (t) => `tensor [${t.shape.join(', ')}]`,
  render: (t) => <TensorModePanel tensor={t} />,
})
