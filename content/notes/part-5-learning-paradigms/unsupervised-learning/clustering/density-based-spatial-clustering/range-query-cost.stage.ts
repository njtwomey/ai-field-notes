/** The range-query cost study of the DBSCAN note, run in the worker. */
import { type CostInput, type CostResult, rangeQueryStudy } from '../_shared/range-query-cost'

export type { CostInput, CostResult }

export function rangeQueryCostStudy(input: CostInput, progress: (fraction: number) => void): CostResult {
  return rangeQueryStudy(input, progress)
}
