import { lotteryStudy, type LotteryInput, type LotteryStudy } from './lottery-run'

/** Run iterative magnitude pruning and its controls in the stage worker. */
export function study(input: LotteryInput, progress: (fraction: number) => void): LotteryStudy {
  return lotteryStudy(input, progress)
}
