/**
 * The DiffPool run behind the assignment figure: a one-layer graph convolution maps one-hot node identities to
 * assignment logits on a ring of three triangles, and Adam minimises DiffPool's two auxiliary losses (link prediction
 * and assignment entropy) with no task loss, so the assignment it finds is the one those losses alone favour. The
 * convolution (the engine's normalised adjacency), the coarsening and the training are composed from engine calls.
 */
import { adjacencyMatrix, graph, normalisedAdjacency } from 'omai-engine/graph'
import { normal, keyFromPath } from 'omai-engine/random'
import {
  add,
  div,
  item,
  log,
  matmul,
  mean,
  mul,
  neg,
  softmax,
  square,
  sub,
  sum,
  toArray,
  transpose,
  type Value,
} from 'omai-engine/tensor'
import { adamSteps } from '../_shared/adam-steps'

/** Three triangles {0, 1, 2}, {3, 4, 5}, {6, 7, 8} joined in a ring by the edges 2-3, 5-6 and 8-0. */
export const EDGES: [number, number][] = [
  [0, 1],
  [1, 2],
  [0, 2],
  [3, 4],
  [4, 5],
  [3, 5],
  [6, 7],
  [7, 8],
  [6, 8],
  [2, 3],
  [5, 6],
  [8, 0],
]
export const N = 9
const GRAPH = graph(EDGES, { nodes: N })
const A = adjacencyMatrix(GRAPH)
/** One graph convolution of one-hot identities, D̃^{-1/2}(A + I)D̃^{-1/2} I W, is the normalised adjacency times W. */
const PROPAGATE = normalisedAdjacency(GRAPH)

/** Optimiser steps between checkpoints. */
export const EVERY = 10

export type Setup = { clusters: number; steps: number; rate: number; entropyWeight: number; seed: number }
export type Checkpoint = {
  step: number
  /** The assignment S, one row of cluster probabilities per node. */
  s: number[][]
  /** The coarsened adjacency S^T A S. */
  coarse: number[][]
  linkLoss: number
  entropy: number
}

type Params = { weight: Value }

/**
 * One DiffPool coarsening (Ying et al. 2018) from assignment logits: S = softmax of the rows, the coarsened adjacency
 * SᵀAS, the link loss ‖A − SSᵀ‖²_F / n² and the mean entropy of the rows of S.
 */
function pooled(p: Params) {
  const s = softmax(matmul(PROPAGATE, p.weight), -1)
  const residual = sub(A, matmul(s, transpose(s)))
  return {
    s,
    adjacency: matmul(matmul(transpose(s), A), s),
    linkLoss: div(sum(square(residual)), N * N),
    entropy: neg(mean(sum(mul(s, log(add(s, 1e-12))), -1))),
  }
}

/** Adam on the link loss plus the weighted entropy, with a checkpoint every few steps. */
export function* diffPoolRun(setup: Setup): Generator<Checkpoint> {
  const loss = (p: Params) => {
    const d = pooled(p)
    return add(d.linkLoss, mul(d.entropy, setup.entropyWeight))
  }
  const start: Params = { weight: mul(normal(keyFromPath(0, 'diffpool/init', setup.seed), [N, setup.clusters]), 0.1) }
  for (const { step, params, diverged } of adamSteps(loss, start, { steps: setup.steps, rate: setup.rate })) {
    if (step % EVERY === 0 || step >= setup.steps || diverged) {
      const d = pooled(params)
      yield {
        step,
        s: toArray(d.s) as number[][],
        coarse: toArray(d.adjacency) as number[][],
        linkLoss: item(d.linkLoss),
        entropy: item(d.entropy),
      }
    }
  }
}
