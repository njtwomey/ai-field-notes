import { type ProbInput, type ProbResult, probabilisticStudy } from './ngboost'

/** NGBoost with natural and ordinary gradients and quantile boosting on funnel data, in the stage worker. */
export function study(input: ProbInput, progress: (fraction: number) => void): ProbResult {
  return probabilisticStudy(input, progress)
}
