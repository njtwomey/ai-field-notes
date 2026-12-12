import type { SimplexState } from 'omai-engine/optim'
import { fromStorage, isTensor, toFlat, type Tensor } from 'omai-engine/tensor'
import { formatValue } from './format'

export type TableauViewProps = {
  /** The tableau, (m + 1) × (k + 1): constraint rows, then the reduced-cost row; the last column is the right-hand side. */
  tableau: Tensor
  /** The basic column of each constraint row (int32, length m), or the column indices. */
  basis: Tensor | ArrayLike<number>
  /** Labels of the k columns. */
  labels: readonly string[]
  /** The column entering at the next pivot (highlighted), or −1. */
  entering?: number
  /** The row leaving at the next pivot (highlighted), or −1. */
  leaving?: number
  /** The ratio test for the entering column, shown beside each row. */
  ratios?: Tensor | ArrayLike<number>
}

/** Short numbers for a dense table: four significant figures, and exact zeros as a dot. */
const cell = (v: number) => (Math.abs(v) < 1e-12 ? '·' : formatValue(Number(v.toPrecision(4))))
const numbers = (v: Tensor | ArrayLike<number>): readonly number[] => (isTensor(v) ? toFlat(v) : Array.from(v))

/** The tableau, basis and last pivot of an omai-engine `simplexAlgorithm` state, as {@link TableauView} props. */
export function simplexTableau(s: SimplexState): Pick<TableauViewProps, 'tableau' | 'basis' | 'entering' | 'leaving'> {
  return {
    tableau: fromStorage(Float64Array.from(s.tableau), [s.rows + 1, s.cols + 1], 'float64'),
    basis: s.basis,
    entering: s.pivot?.entering ?? -1,
    leaving: s.pivot?.leaving ?? -1,
  }
}

const HEAD = 'h-7 border-b px-2 text-right align-middle text-xs font-medium whitespace-nowrap text-muted-foreground'
const CELL = 'px-2 py-1 align-middle whitespace-nowrap'

/**
 * A simplex tableau: one row per constraint, labelled by its basic variable, the reduced-cost row last, and the
 * right-hand side. The entering column, the leaving row and their pivot are highlighted, with the ratio test beside.
 */
export function TableauView({ tableau, basis, labels, entering = -1, leaving = -1, ratios }: TableauViewProps) {
  const rows = tableau.shape[0] ?? 0
  const width = tableau.shape[1] ?? 0
  const t = toFlat(tableau)
  const b = numbers(basis)
  const q = ratios ? numbers(ratios) : null
  return (
    <div className="overflow-x-auto">
      <table className="w-full caption-bottom text-xs">
        <thead>
          <tr className="border-b">
            <th className={`${HEAD} text-left`}>basis</th>
            {labels.map((l, j) => (
              <th key={j} className={`${HEAD} ${j === entering ? 'bg-muted font-semibold text-foreground' : ''}`}>
                {l}
              </th>
            ))}
            <th className={HEAD}>rhs</th>
            {q && <th className={HEAD}>ratio</th>}
          </tr>
        </thead>
        <tbody>
          {Array.from({ length: rows }, (_, i) => {
            const objective = i === rows - 1
            return (
              <tr
                key={i}
                className={`border-b last:border-0 ${objective ? 'border-t-2' : ''} ${i === leaving ? 'bg-muted/60' : ''}`}
              >
                <td className={`${CELL} font-medium`}>{objective ? 'd' : labels[b[i] ?? -1]}</td>
                {Array.from({ length: width }, (_, j) => (
                  <td
                    key={j}
                    className={`${CELL} text-right font-mono tabular-nums ${j === entering ? 'bg-muted' : ''} ${
                      i === leaving && j === entering
                        ? 'font-bold text-foreground ring-1 ring-foreground ring-inset'
                        : ''
                    }`}
                  >
                    {cell(t[i * width + j] ?? 0)}
                  </td>
                ))}
                {q && (
                  <td className={`${CELL} text-right font-mono text-muted-foreground tabular-nums`}>
                    {objective || !Number.isFinite(q[i] ?? Number.NaN) ? '' : cell(q[i] ?? 0)}
                  </td>
                )}
              </tr>
            )
          })}
        </tbody>
      </table>
    </div>
  )
}
