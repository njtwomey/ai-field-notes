import { batchNormStudy, type BatchNormInput, type BatchNormStudy } from './batchnorm-run'

/** Train the batch-normalised network and measure its statistics in the stage worker. */
export function study(input: BatchNormInput, progress: (fraction: number) => void): BatchNormStudy {
  return batchNormStudy(input, progress)
}
