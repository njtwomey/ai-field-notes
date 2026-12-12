/**
 * Poincaré embeddings of a balanced tree's transitive closure, trained in the stage worker in the Poincaré disc by
 * Riemannian SGD and in the Euclidean plane by SGD with the same loss, negatives and rate. Returns about 60 frames of
 * both embeddings with their reconstruction scores, for the figure's player.
 */

import {
  balancedTreeOf,
  type Geometry,
  poincareEmbedding,
  reconstruction,
  transitiveClosure,
} from '../_shared/hyperbolic'

/** The tree and the training settings shared by both geometries. */
export interface TrainingInput {
  readonly branching: number
  readonly depth: number
  readonly epochs: number
  readonly rate: number
  readonly negatives: number
  readonly burnIn: number
  readonly seed: number
}

/** One geometry's run, frame by frame. */
export interface TrainingRun {
  /** Node positions per frame, `[frames][n][2]`. */
  readonly z: number[][][]
  /** Mean loss of the epoch that ends at each frame (NaN at epoch 0). */
  readonly loss: number[]
  readonly meanRank: number[]
  readonly map: number[]
}

/** Both runs on the same tree. */
export interface TrainingResult {
  readonly input: TrainingInput
  readonly n: number
  readonly edges: [number, number][]
  readonly depth: number[]
  /** The first-level subtree each node belongs to (−1 for the root). */
  readonly branch: number[]
  readonly pairs: number
  /** The epoch at each frame. */
  readonly epochs: number[]
  readonly poincare: TrainingRun
  readonly euclidean: TrainingRun
}

/** Train both geometries and keep about 60 evenly spaced frames. */
export function trainTree(input: TrainingInput, progress: (fraction: number) => void): TrainingResult {
  const tree = balancedTreeOf(input.branching, input.depth)
  const { pairs, related } = transitiveClosure(tree)
  const stride = Math.max(1, Math.ceil(input.epochs / 60))
  const keep = (epoch: number) => epoch % stride === 0 || epoch === input.epochs
  const epochs: number[] = []
  for (let e = 0; e <= input.epochs; e++) if (keep(e)) epochs.push(e)
  const run = (geometry: Geometry, offset: number): TrainingRun => {
    const out: TrainingRun = { z: [], loss: [], meanRank: [], map: [] }
    poincareEmbedding(
      tree.n,
      pairs,
      {
        geometry,
        dimension: 2,
        epochs: input.epochs,
        rate: input.rate,
        negatives: input.negatives,
        burnIn: input.burnIn,
        seed: input.seed,
      },
      (epoch, z, loss) => {
        if (!keep(epoch)) return
        const score = reconstruction(z, related, geometry)
        out.z.push(z.map((p) => [...p]))
        out.loss.push(loss)
        out.meanRank.push(score.meanRank)
        out.map.push(score.map)
        progress(offset + (0.5 * epoch) / Math.max(input.epochs, 1))
      },
    )
    return out
  }
  const branch = tree.parent.map((_, v) => {
    if (tree.parent[v] < 0) return -1
    let a = v
    while (tree.parent[tree.parent[a]] >= 0) a = tree.parent[a]
    return tree.children[0].indexOf(a)
  })
  const poincare = run('poincare', 0)
  const euclidean = run('euclidean', 0.5)
  return {
    input,
    n: tree.n,
    edges: tree.edges,
    depth: tree.depth,
    branch,
    pairs: pairs.length,
    epochs,
    poincare,
    euclidean,
  }
}
