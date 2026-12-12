/**
 * The two-network similarity study in the site's stage worker: train both networks, compare every pair of layers and
 * return the activations and matrices as plain arrays.
 */
import { type SimilarityInput, type SimilarityResult, twoNetworks } from './similarity'

/** Runs {@link twoNetworks} for the figure. */
export function similarityStudy(input: SimilarityInput, progress: (fraction: number) => void): SimilarityResult {
  return twoNetworks(input, progress)
}
