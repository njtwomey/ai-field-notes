/** The deep embedded clustering run of the figure, in the stage worker (`_shared/deep-clustering`). */
import { decRun as run, type DecInput, type DecResult } from '../_shared/deep-clustering'

/** Pretrain the autoencoder, start the centres with k-means and run DEC, recording checkpoints. */
export function decRun(input: DecInput, progress: (fraction: number) => void): DecResult {
  return run(input, progress)
}
