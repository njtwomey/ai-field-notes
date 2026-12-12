/**
 * The planted-partition graph shared by the oversmoothing and residual figures, the weight-free propagation stacks they
 * compare, and the linear readout that scores a layer's node features: two communities of 20 nodes with 2-D features,
 * 4 labelled nodes per community, and a ridge regression of the ±1 labels on the features, scored on the 32 unlabelled
 * nodes. Everything is composed from omai-engine calls.
 */
import { graph, type Graph, normalisedAdjacency, dirichletEnergy } from 'omai-engine/graph'
import { makeContextualSbm } from 'omai-engine/datasets'
import { linearModel } from 'omai-engine/linear'
import { dropEdge, pairNorm } from 'omai-engine/nn'
import { eigvalsh } from 'omai-engine/numerics/linalg'
import { foldIn, type Key, keyFromPath } from 'omai-engine/random'
import { add, item, matmul, mul, tensor, toArray, toFlat, type Value } from 'omai-engine/tensor'

/** Nodes per community. */
export const BLOCK = 20
/** The labelled nodes: the first four of each community. */
export const LABELLED = [0, 1, 2, 3, BLOCK, BLOCK + 1, BLOCK + 2, BLOCK + 3]
/** The ridge penalty of the readout, the analogue of weight decay. */
export const READOUT_L2 = 0.05

/** A planted-partition graph with node features. */
export interface Communities {
  graph: Graph
  /** Its edges, each once. */
  edges: [number, number][]
  /** Node features, one row of 2 per node. */
  x: number[][]
  /** Community of each node, 0 or 1. */
  y: number[]
  /** Share of edges inside a community. */
  homophily: number
}

/**
 * Two communities of 20 nodes, in order: an edge joins two nodes with probability `pIn` inside a community and `pOut`
 * across; node features are $\xvec_i = \evec_{y_i} + \epsilonvec_i$ in $\reals^2$ with standard normal noise.
 *
 * @param seed The random seed.
 * @param pIn Edge probability inside a community.
 * @param pOut Edge probability across communities.
 * @returns The graph, the features and the communities.
 */
export function plantedPartition(seed: number, pIn: number, pOut: number): Communities {
  const g = makeContextualSbm(keyFromPath(0, seed, 'planted-partition'), {
    sizes: [BLOCK, BLOCK],
    pIn,
    pOut,
    order: 'blocks',
    features: 2,
    mu: 1,
    meanDirection: 'axis',
  }).data.graphs[0]
  const edges = g ? (toArray(g.edges) as [number, number][]) : []
  const y = g?.nodeLabels ? Array.from(toFlat(g.nodeLabels), (v) => Math.round(v)) : []
  return {
    graph: graph(edges, { nodes: 2 * BLOCK }),
    edges,
    x: g?.nodeFeatures ? (toArray(g.nodeFeatures) as number[][]) : [],
    y,
    homophily: edges.length ? edges.filter(([a, b]) => y[a] === y[b]).length / edges.length : NaN,
  }
}

/** The weight-free layer rules compared by the figures. */
export type PropagationVariant = 'plain' | 'residual' | 'initial-residual' | 'pairnorm' | 'dropedge'

/** Options of {@link propagationStack}. */
export interface StackOptions {
  depth: number
  variant?: PropagationVariant
  /** The initial-residual weight α (default 0.1). */
  alpha?: number
  /** The DropEdge probability (default 0.2). */
  dropProbability?: number
  /** The key of the DropEdge draws, one per layer. */
  key?: Key
}

/**
 * Every layer of a weight-free propagation stack, $\Hmat^{(0)} = \Xmat, \dots, \Hmat^{(L)}$, with $\hat\Amat$ the GCN
 * matrix with self-loops: plain $\hat\Amat\Hmat$, the averaged residual $\tfrac12(\Hmat + \hat\Amat\Hmat)$, the
 * initial residual $(1 - \alpha)\hat\Amat\Hmat + \alpha\Xmat$ (GCNII with $\Wmat = \Imat$), PairNorm after each
 * $\hat\Amat\Hmat$, or DropEdge ($\hat\Amat$ rebuilt each layer from the edges that survive a fresh draw).
 *
 * @param c The planted partition.
 * @param options The depth, the rule and its parameter.
 * @returns $L + 1$ arrays of rows, layer 0 the input.
 */
export function propagationStack(c: Communities, options: StackOptions): number[][][] {
  const { depth, variant = 'plain', alpha = 0.1, dropProbability = 0.2 } = options
  const n = c.x.length
  const gcn = (g: Graph): Value => normalisedAdjacency(g, { selfLoops: true })
  const fixed = gcn(c.graph)
  const x0 = tensor(c.x)
  const layers: Value[] = [x0]
  const pairs = c.edges.length ? [c.edges.map((e) => e[0]), c.edges.map((e) => e[1])] : [[], []]
  for (let l = 1; l <= depth; l++) {
    const h = layers[l - 1]
    let next: Value
    if (variant === 'dropedge') {
      const kept = c.edges.length
        ? (toArray(
            dropEdge(foldIn(options.key ?? keyFromPath(0, 'dropedge'), l), pairs, dropProbability).edgeIndex,
          ) as number[][])
        : [[], []]
      const thinned = graph(
        kept[0].map((a, k): [number, number] => [a, kept[1][k]]),
        { nodes: n },
      )
      next = matmul(gcn(thinned), h)
    } else {
      const ah = matmul(fixed, h)
      if (variant === 'plain') next = ah
      else if (variant === 'residual') next = mul(add(ah, h), 0.5)
      else if (variant === 'initial-residual') next = add(mul(ah, 1 - alpha), mul(x0, alpha))
      else next = pairNorm(ah, { eps: 0 })
    }
    layers.push(next)
  }
  return layers.map((h) => toArray(h) as number[][])
}

/**
 * The degree-normalised Dirichlet energy $\tfrac12 \sum_{i \ne j} \tilde A_{ij} \lVert \hvec_i/\sqrt{\tilde d_i} -
 * \hvec_j/\sqrt{\tilde d_j} \rVert^2$ with $\tilde\Amat = \Amat + \Imat$ (computed as an edge sum, accurate at small
 * energies).
 *
 * @param c The planted partition.
 * @param h Node features, one row per node.
 * @returns The energy, at least 0.
 */
export function energy(c: Communities, h: readonly number[][]): number {
  return item(dirichletEnergy(c.graph, h as number[][], { normalisation: 'gcn' }))
}

/**
 * Accuracy on the unlabelled nodes of a ridge readout fitted to the labelled nodes' ±1 labels, predicting by sign.
 *
 * @param h Node features, one row per node.
 * @param y Every node's community (only the labelled ones are fitted).
 * @param l2 The ridge penalty.
 * @returns The share of unlabelled nodes classified correctly.
 */
export function readoutAccuracy(h: readonly number[][], y: readonly number[], l2 = READOUT_L2): number {
  const train = LABELLED
  // Ridge with an unpenalised intercept; omai scales the penalty per sample, so l2 on the summed loss is l2 / n.
  const model = linearModel({ alpha: l2 / train.length }).fit({
    x: train.map((i) => h[i]),
    y: train.map((i) => (y[i] === 1 ? 1 : -1)),
  })
  const score = toFlat(model.predict(h))
  let right = 0
  let count = 0
  for (let i = 0; i < h.length; i++) {
    if (train.includes(i)) continue
    count++
    if (score[i] > 0 === (y[i] === 1)) right++
  }
  return count > 0 ? right / count : NaN
}

/**
 * The eigenvalues of the GCN matrix $\hat\Amat = \tilde\Dmat^{-1/2}(\Amat + \Imat)\tilde\Dmat^{-1/2}$ in descending order
 * and the contraction $\lambda = \max(\lvert\mu_2\rvert, \lvert\mu_N\rvert)$, which bounds the decay of the energy per layer.
 *
 * @param c The planted partition.
 * @returns The eigenvalues, largest first, and $\lambda$.
 */
export function gcnSpectrum(c: Communities): { values: number[]; contraction: number } {
  const values = Array.from(toFlat(eigvalsh(normalisedAdjacency(c.graph, { selfLoops: true })))).reverse()
  return { values, contraction: Math.max(Math.abs(values[1]), Math.abs(values[values.length - 1])) }
}
