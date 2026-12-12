/** The sparse-autoencoder study in the site's stage worker: train and score, plain arrays out. */
import { type SparseAutoencoderInput, type SparseAutoencoderResult, sparseAutoencoderRun } from './sparse-autoencoder'

/** Runs {@link sparseAutoencoderRun} for the figure of sparse-autoencoder. */
export function train(input: SparseAutoencoderInput, progress: (fraction: number) => void): SparseAutoencoderResult {
  return sparseAutoencoderRun(input, progress)
}
