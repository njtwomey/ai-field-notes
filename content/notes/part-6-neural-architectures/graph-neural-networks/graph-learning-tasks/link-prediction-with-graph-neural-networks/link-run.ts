/**
 * The graph autoencoder run behind the link prediction figure (Kipf and Welling 2016): a planted three-community graph
 * with 15% of its edges held out (engine `splitEdges`), an encoder of two graph convolutions (engine `gcnConv`,
 * symmetric normalisation with self-loops, no bias, Glorot-uniform weights) with a ReLU between, a dot-product decoder,
 * and full-batch Adam on the binary cross-entropy of the training edges against as many non-edges drawn afresh at
 * every step. The neighbourhood heuristics are the engine's `linkPredictionScores`.
 */
import { linkPredictionScores, splitEdges, stochasticBlockModel } from 'omai-engine/graph'
import { binaryCrossEntropyWithLogits } from 'omai-engine/losses'
import { rocAucScore } from 'omai-engine/metrics'
import { gcnConv, xavierUniform } from 'omai-engine/nn'
import { keyFromPath, randint } from 'omai-engine/random'
import { eye, mul, ones, relu, sum, take, tensor, toFlat, type Value } from 'omai-engine/tensor'
import { adamSteps } from '../_shared/adam-steps'

export const BLOCKS = 3
export const SIZE = 20
export const N = BLOCKS * SIZE
const HIDDEN = 16
const EMBEDDING = 8
/** Optimiser steps between checkpoints. */
const EVERY = 5

const auc = (labels: readonly number[], scores: readonly number[]) => rocAucScore(labels, scores).estimate.value

/** Three planted communities of 20 nodes; 15% of the edges held out, and as many non-edges. */
export const DATA = (() => {
  const p = (r: number, s: number) => (r === s ? 0.3 : 0.02)
  const g = stochasticBlockModel(
    keyFromPath(0, 'link/graph'),
    [SIZE, SIZE, SIZE],
    Array.from({ length: BLOCKS }, (_, r) => Array.from({ length: BLOCKS }, (_, s) => p(r, s))),
  )
  const split = splitEdges(keyFromPath(0, 'link/split'), g, 0.15)
  const pairs = [...split.testPositive, ...split.testNegative]
  const labels = [...split.testPositive.map(() => 1), ...split.testNegative.map(() => 0)]
  const score = (kind: 'common-neighbours' | 'adamic-adar') => linkPredictionScores(split.train, pairs, { kind }).scores
  return {
    split,
    pairs,
    labels,
    trainEdges: split.train.edges.map((e) => [e.source, e.target] as const),
    commonNeighbours: auc(labels, score('common-neighbours')),
    adamicAdar: auc(labels, score('adamic-adar')),
  }
})()

export type Features = 'identity' | 'constant'
export type Setup = { features: Features; steps: number; rate: number; seed: number }
export type LinkCheckpoint = { step: number; loss: number; auc: number; scores: number[] }

type Params = { first: Value; second: Value }

/** Full-batch Adam on the training edges against fresh non-edges, with a checkpoint every few steps. */
export function* linkPredictionRun(setup: Setup): Generator<LinkCheckpoint> {
  const x = setup.features === 'identity' ? eye(N) : ones([N, 1])
  const features = setup.features === 'identity' ? N : 1
  const positives = DATA.trainEdges
  const edgeIndex = tensor([positives.flatMap(([u, v]) => [u, v]), positives.flatMap(([u, v]) => [v, u])], {
    dtype: 'int32',
  })
  const present = new Set(positives.map(([u, v]) => Math.min(u, v) * N + Math.max(u, v)))
  const encode = (p: Params) => gcnConv(relu(gcnConv(x, edgeIndex, p.first)), edgeIndex, p.second)
  const pairScores = (z: Value, pairs: readonly (readonly [number, number])[]) =>
    sum(
      mul(
        take(
          z,
          pairs.map((q) => q[0]),
          0,
        ),
        take(
          z,
          pairs.map((q) => q[1]),
          0,
        ),
      ),
      1,
    )
  const targets = tensor([...positives.map(() => 1), ...positives.map(() => 0)])
  /** As many node pairs that are not training edges as there are training edges, drawn uniformly. */
  const nonEdges = (draw: number) => {
    const out: [number, number][] = []
    for (let round = 0; out.length < positives.length; round++) {
      const d = toFlat(
        randint(keyFromPath(0, 'link', setup.seed, 'negatives', draw, round), [4 * positives.length], 0, N),
      )
      for (let k = 0; k + 1 < d.length && out.length < positives.length; k += 2) {
        const u = Math.min(d[k], d[k + 1])
        const v = Math.max(d[k], d[k + 1])
        if (u !== v && !present.has(u * N + v)) out.push([u, v])
      }
    }
    return out
  }
  let draws = 0
  const loss = (p: Params) =>
    binaryCrossEntropyWithLogits(pairScores(encode(p), [...positives, ...nonEdges(draws++)]), targets)
  const start: Params = {
    first: xavierUniform(keyFromPath(0, 'link', setup.seed, 'first'), [HIDDEN, features]),
    second: xavierUniform(keyFromPath(0, 'link', setup.seed, 'second'), [EMBEDDING, HIDDEN]),
  }
  for (const { step, params, loss: l, diverged } of adamSteps(loss, start, { steps: setup.steps, rate: setup.rate })) {
    if (step % EVERY === 0 || step >= setup.steps || diverged) {
      const scores = toFlat(pairScores(encode(params), DATA.pairs))
      yield { step, loss: l, auc: auc(DATA.labels, scores), scores }
    }
  }
}
