import { autoencoderRun, type AutoencoderRun, type AutoencoderRunOptions } from './autoencoder-run'
import { pointCloud, type CloudSpec } from './data'

/** What a figure sends: the data's recipe (so no tensor crosses over) and the run's options. */
export interface TrainInput {
  readonly cloud: CloudSpec
  readonly options: AutoencoderRunOptions
}

/** Train an autoencoder on a point cloud in the stage worker. */
export function train(input: TrainInput, progress: (fraction: number) => void): AutoencoderRun {
  return autoencoderRun(pointCloud(input.cloud), input.options, progress)
}
