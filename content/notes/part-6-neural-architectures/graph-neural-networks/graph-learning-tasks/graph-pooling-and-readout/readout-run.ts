/**
 * The graph-classification run behind the readout figure: the same two-layer message passing network trained four
 * times, once per readout, on cycles, stars and random trees with constant node features. The layers, the readouts,
 * the loss and the optimiser are omai calls; the graphs come from this sub-chapter's `graphFamilies`.
 */
import { crossEntropy } from 'omai-engine/losses'
import { edgeSoftmax, globalPool, messagePassing } from 'omai-engine/nn'
import { adam, minimizer } from 'omai-engine/optim'
import { keyFromPath, normal } from 'omai-engine/random'
import { add, argmax, matmul, mul, ones, relu, tanh, toFlat, zeros, type Value } from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'
import { batchGraphs, type GraphBatch } from '../_shared/graph-batch'
import { graphFamilies } from '../_shared/graph-families'

export const READOUTS = ['sum', 'mean', 'max', 'attention'] as const
export type Readout = (typeof READOUTS)[number]
export type Task = 'family' | 'size'

/** Graphs in the training and test sets. */
export const TRAIN = 60
export const TEST = 30
/** Hidden width of both layers. */
const HIDDEN = 16
/** The size task's threshold: graphs with at least this many nodes are "large". */
export const LARGE = 10
/** Optimiser steps between checkpoints. */
const EVERY = 10

export type Setup = { task: Task; steps: number; rate: number; seed: number }
export type Checkpoint = {
  step: number
  loss: Record<Readout, number>
  train: Record<Readout, number>
  test: Record<Readout, number>
}

type Params = {
  w0: Value
  b0: Value
  w1: Value
  b1: Value
  gate: Value
  w2: Value
  b2: Value
  w3: Value
  b3: Value
}

/** The data: 90 graphs, the first 60 for training; labels for both tasks. */
export const DATA = graphFamilies('graph-readout/data', { count: TRAIN + TEST, minNodes: 6, maxNodes: 13 })
const labelsFor = (task: Task) => (task === 'family' ? [...DATA.family] : DATA.size.map((n) => (n >= LARGE ? 1 : 0)))
const TRAIN_BATCH = batchGraphs(DATA.graphs.slice(0, TRAIN))
const TEST_BATCH = batchGraphs(DATA.graphs.slice(TRAIN))

/**
 * Two GIN-0 layers $\hvec' = \tanh((\hvec + \sum_{u \in \Ncal(v)} \hvec_u)\Wmat + \bvec)$ from a constant
 * feature 1 on every node, the readout, and a one-hidden-layer ReLU classifier on the graph vector. The attention
 * readout weights each node by the softmax of its gate score over its own graph (omai's `edgeSoftmax` grouped by the
 * batch vector) and sums.
 */
function logits(p: Params, b: GraphBatch, readout: Readout): Value {
  let h: Value = ones([b.nodes, 1])
  for (const [w, c] of [
    [p.w0, p.b0],
    [p.w1, p.b1],
  ] as const)
    h = tanh(add(matmul(add(h, messagePassing(h, b.edgeIndex, { numNodes: b.nodes })), w), c))
  const pooled =
    readout === 'attention'
      ? globalPool(mul(h, edgeSoftmax(matmul(h, p.gate), b.batch, b.graphs)), b.batch, 'sum', b.graphs)
      : globalPool(h, b.batch, readout, b.graphs)
  return add(matmul(relu(add(matmul(pooled, p.w2), p.b2)), p.w3), p.b3)
}

function init(classes: number, seed: number): Params {
  const draw = (name: string, shape: number[]) => normal(keyFromPath(0, 'graph-readout/init', seed, name), shape)
  return {
    w0: draw('w0', [1, HIDDEN]),
    b0: zeros([HIDDEN]),
    w1: mul(draw('w1', [HIDDEN, HIDDEN]), 1 / Math.sqrt(HIDDEN)),
    b1: zeros([HIDDEN]),
    gate: mul(draw('gate', [HIDDEN, 1]), 1 / Math.sqrt(HIDDEN)),
    w2: mul(draw('w2', [HIDDEN, HIDDEN]), 1 / Math.sqrt(HIDDEN)),
    b2: zeros([HIDDEN]),
    w3: mul(draw('w3', [HIDDEN, classes]), 1 / Math.sqrt(HIDDEN)),
    b3: zeros([classes]),
  }
}

const accuracy = (p: Params, b: GraphBatch, readout: Readout, labels: readonly number[]) => {
  const predicted = toFlat(argmax(logits(p, b, readout), -1))
  return predicted.filter((c, i) => c === labels[i]).length / labels.length
}

/** Full-batch Adam for every readout in turn, one step each per round, with a checkpoint every few steps. */
export function* readoutRun(setup: Setup): Generator<Checkpoint> {
  const labels = labelsFor(setup.task)
  const classes = setup.task === 'family' ? 3 : 2
  const yTrain = labels.slice(0, TRAIN)
  const runs = READOUTS.map((readout) =>
    iterate(
      minimizer(
        (p) => crossEntropy(logits(p as Params, TRAIN_BATCH, readout), yTrain),
        init(classes, setup.seed),
        adam({ learningRate: setup.rate }),
      ),
      { maxSteps: setup.steps },
    ),
  )
  const state = READOUTS.map(() => null as null | { params: Params; loss: number })
  const checkpoint = (step: number): Checkpoint => {
    const rec = (f: (k: number, r: Readout) => number) =>
      Object.fromEntries(READOUTS.map((r, k) => [r, f(k, r)])) as Record<Readout, number>
    return {
      step,
      loss: rec((k) => state[k]!.loss),
      train: rec((k, r) => accuracy(state[k]!.params, TRAIN_BATCH, r, labels.slice(0, TRAIN))),
      test: rec((k, r) => accuracy(state[k]!.params, TEST_BATCH, r, labels.slice(TRAIN))),
    }
  }
  for (let step = 0; step <= setup.steps; step++) {
    runs.forEach((it, k) => {
      const next = it.next()
      if (!next.done && Number.isFinite(next.value.state.value))
        state[k] = { params: next.value.state.params as Params, loss: next.value.state.value }
    })
    if (step % EVERY === 0 || step === setup.steps) yield checkpoint(step)
  }
}
