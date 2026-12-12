/** Worker stage of the LoRA rank figure: one target fitted at several ranks. */
import { lowRankStudy, type LowRankFitOptions, type LowRankRun, type LowRankTargetOptions } from './low-rank-fit.ts'

/** Input of {@link lowRank}: the target, the fit options and each rank with its colour slot. */
export interface LowRankInput {
  readonly target: LowRankTargetOptions
  readonly options: Omit<LowRankFitOptions, 'rank'>
  readonly roles: { readonly rank: number; readonly slot: number }[]
}

/** The fit at each rank, in the order given. */
export function lowRank(input: LowRankInput, progress: (fraction: number) => void): LowRankRun[] {
  return lowRankStudy(input, progress)
}
