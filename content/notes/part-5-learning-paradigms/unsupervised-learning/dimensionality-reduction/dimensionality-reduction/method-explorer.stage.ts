/**
 * The method explorer of the dimensionality-reduction overview, run in the site's stage worker: one of five toy
 * manifolds embedded by one engine method, scored by trustworthiness and continuity at ten neighbours.
 */
import { distances, embed, manifold, neighbourQuality, type DatasetId, type MethodId } from '../../_shared/manifold'

/** Points in every data set. */
export const EXPLORER_N = 240
/** Neighbourhood size at which trustworthiness and continuity are scored, fixed so that methods compare fairly. */
export const SCORE_K = 10

/** What the stage is given. */
export interface ExplorerInput {
  readonly dataset: DatasetId
  readonly method: MethodId
  /** The neighbourhood size of the graph methods (and the kernel widths). */
  readonly k: number
}

/** One embedding and its scores; `y` is empty when Isomap's neighbour graph is disconnected. */
export interface ExplorerResult {
  readonly input: ExplorerInput
  readonly y: number[][]
  readonly connected: boolean
  readonly trust: number
  readonly cont: number
}

/** Embed the data set with the method and score the embedding. */
export function methodExplorer(input: ExplorerInput, progress: (fraction: number) => void): ExplorerResult {
  const m = manifold(input.dataset, EXPLORER_N)
  const { y } = embed(input.method, m.x, distances(m.x), input.k)
  progress(1)
  if (y === null) return { input, y: [], connected: false, trust: Number.NaN, cont: Number.NaN }
  return { input, y, connected: true, ...neighbourQuality(m.x, y, SCORE_K) }
}
