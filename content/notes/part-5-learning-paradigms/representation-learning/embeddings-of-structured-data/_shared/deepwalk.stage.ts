/**
 * DeepWalk and node2vec for the figures of this sub-chapter, run in the site's stage worker: omai-engine
 * `node2vecEmbedding` (biased second-order random walks from every node, p = q = 1 being DeepWalk's uniform walk, then
 * skip-gram with negative sampling with word2vec's own SGD and a fixed window, as in the NetMF analysis). The same walks
 * are drawn again from the key `node2vecEmbedding` gives them, for their window co-occurrence counts
 * (`walkCooccurrence`). Returns the node vectors, the context vectors and the counts.
 */

import { node2vecEmbedding, walkCooccurrence } from 'omai-engine/embedding'
import { graph, node2vecWalks } from 'omai-engine/graph'
import { foldIn, keyFromPath } from 'omai-engine/random'
import { toArray } from 'omai-engine/tensor'
import type { Edge } from './graphs'

/** What one run needs: the graph, the walk sampler and the skip-gram settings. */
export interface DeepWalkInput {
  readonly n: number
  readonly edges: readonly Edge[]
  /** node2vec's return parameter (1 for DeepWalk). */
  readonly p: number
  /** node2vec's in-out parameter (1 for DeepWalk). */
  readonly q: number
  readonly walksPerNode: number
  /** Steps per walk. */
  readonly length: number
  /** Context positions on each side. */
  readonly window: number
  readonly dimension: number
  readonly negatives: number
  readonly epochs: number
  readonly seed: number
}

/** The trained vectors, one row per node, and the walk statistics. */
export interface DeepWalkResult {
  /** Node (input) vectors, `[n, dimension]`. */
  readonly vectors: number[][]
  /** Context (output) vectors, `[n, dimension]`. */
  readonly contexts: number[][]
  /** Window co-occurrence counts of the walks, both directions, `[n, n]`. */
  readonly counts: number[][]
  /** The number of (node, context) pairs, `|D|`. */
  readonly total: number
  /** The skip-gram loss at the end. */
  readonly loss: number
  /** The input that produced this result. */
  readonly input: DeepWalkInput
}

/** Sample the walks and fit skip-gram with negative sampling to them. */
export function deepWalk(input: DeepWalkInput, progress: (fraction: number) => void): DeepWalkResult {
  const { n } = input
  const g = graph(
    input.edges.map(([a, b]) => [a, b]),
    { nodes: n },
  )
  const key = keyFromPath(input.seed, 1)
  const model = node2vecEmbedding(
    g,
    {
      p: input.p,
      q: input.q,
      walksPerNode: input.walksPerNode,
      length: input.length,
      window: input.window,
      dimension: input.dimension,
      negatives: input.negatives,
      epochs: input.epochs,
    },
    key,
  )
  progress(0.9)
  // node2vecEmbedding draws its walks from foldIn(key, 0): the same walks, for their pair counts.
  const starts = Array.from({ length: n }, (_, i) => i)
  const walks = node2vecWalks(g, starts, input.length, foldIn(key, 0), {
    p: input.p,
    q: input.q,
    walksPerNode: input.walksPerNode,
  })
  const pairs = walkCooccurrence(walks, n, input.window)
  return {
    vectors: toArray(model.vectors) as number[][],
    contexts: toArray(model.contexts) as number[][],
    counts: toArray(pairs.counts) as number[][],
    total: pairs.total,
    loss: model.loss,
    input,
  }
}
