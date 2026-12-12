/**
 * The experiment behind the molecular property figure: synthetic molecules from this sub-chapter's generator, split
 * by scaffold or at random; a count-fingerprint ridge regression (engine `linearModel`); and a three-layer message
 * passing network with one weight matrix per bond order and a sum readout of per-atom outputs, trained by full-batch
 * Adam (engine `minimizer` with `adam`). The molecules and their fingerprints come from the note's generator
 * (`molecules.ts`); this file fixes the recipe.
 */
import { linearModel } from 'omai-engine/linear'
import { mse } from 'omai-engine/losses'
import { rootMeanSquaredError } from 'omai-engine/metrics'
import { globalPool, messagePassing } from 'omai-engine/nn'
import { adam, minimizer } from 'omai-engine/optim'
import { keyFromPath, normal, permutation } from 'omai-engine/random'
import { add, concat, matmul, mul, relu, tensor, toFlat, zeros, type Value } from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'
import { batchGraphs, type GraphBatch } from '../_shared/graph-batch'
import { ATOM_FEATURES, atomFeatures, countFingerprints, smallMolecules, type Molecule } from './molecules'

export const COUNT = 180
const HIDDEN = 12
const LAYERS = 3
/** Optimiser steps between checkpoints. */
const EVERY = 10

/** The molecules, drawn once. */
export const MOLECULES: readonly Molecule[] = smallMolecules('molecules/data', { count: COUNT })

export type SplitKind = 'scaffold' | 'random'
/** Scaffold split: the five-rings are the test set. Random split: the same number of test molecules at random. */
export function splitOf(kind: SplitKind): { train: number[]; test: number[] } {
  const test =
    kind === 'scaffold'
      ? MOLECULES.flatMap((m, i) => (m.scaffold === 'ring5' ? [i] : []))
      : (() => {
          const n = MOLECULES.filter((m) => m.scaffold === 'ring5').length
          const order = toFlat(permutation(keyFromPath(0, 'molecules/random-split'), COUNT))
          return order.slice(0, n).sort((a, b) => a - b)
        })()
  const inTest = new Set(test)
  return { train: MOLECULES.flatMap((_, i) => (inTest.has(i) ? [] : [i])), test }
}

const rmse = (pred: readonly number[], truth: readonly number[]) => rootMeanSquaredError(truth, pred).estimate.value

/** Ridge regression on count fingerprints up to a radius; the vocabulary comes from the training molecules. */
export function fingerprintModel(kind: SplitKind, radius: number) {
  const { train, test } = splitOf(kind)
  const trainMols = train.map((i) => MOLECULES[i])
  const testMols = test.map((i) => MOLECULES[i])
  const fit = countFingerprints(trainMols, radius)
  const counts = fit.counts
  const yTrain = trainMols.map((m) => m.property)
  // A ridge penalty of 0.1 on the summed squared error is alpha = 0.1 / n on the engine's per-sample loss.
  const model = linearModel({ alpha: 0.1 / trainMols.length }).fit({ x: counts, y: yTrain })
  const predictTrain = toFlat(model.predict(counts))
  const predictTest = toFlat(model.predict(countFingerprints(testMols, radius, trainMols).counts))
  return {
    vocabulary: fit.vocabulary.length,
    predictTest,
    trainRmse: rmse(predictTrain, yTrain),
    testRmse: rmse(
      predictTest,
      testMols.map((m) => m.property),
    ),
  }
}

/** A set of molecules as one batch: two edge indices, one per bond order, the atom features and the batch vector. */
function batchOf(mols: readonly Molecule[]) {
  const byOrder = (order: number) =>
    mols.map((m) => ({
      nodes: m.atoms.length,
      directed: false,
      edges: m.bonds.filter((b) => b[2] === order).map(([from, to]) => ({ from, to })),
    }))
  const single = batchGraphs(byOrder(1))
  const double = batchGraphs(byOrder(2))
  return {
    single,
    double,
    batch: single.batch,
    graphs: single.graphs,
    x: tensor(mols.flatMap(atomFeatures)),
  }
}
type Batch = ReturnType<typeof batchOf>

type Params = { self: Value[]; single: Value[]; double: Value[]; bias: Value[]; out: Value; outBias: Value }

/** The sum over each atom's neighbours along the bonds of one order. */
const neighbourSum = (b: GraphBatch, h: Value) => messagePassing(h, b.edgeIndex, { numNodes: b.nodes })

/**
 * Per-atom outputs: three layers $\hvec' = \mathrm{ReLU}(\hvec\Wmat_0 + \sum_{\text{single}} \hvec_u \Wmat_1 +
 * \sum_{\text{double}} \hvec_u \Wmat_2 + \bvec)$, then a linear map of the concatenated layers to one number per atom.
 */
function atomOutputs(p: Params, b: Batch): Value {
  let h: Value = b.x
  const layers: Value[] = []
  for (let l = 0; l < LAYERS; l++) {
    h = relu(
      add(
        add(
          add(matmul(h, p.self[l]), matmul(neighbourSum(b.single, h), p.single[l])),
          matmul(neighbourSum(b.double, h), p.double[l]),
        ),
        p.bias[l],
      ),
    )
    layers.push(h)
  }
  return add(matmul(concat(layers, 1), p.out), p.outBias)
}

function init(seed: number): Params {
  const w = (name: string, l: number, rows: number) =>
    mul(normal(keyFromPath(0, 'molecules/init', seed, name, l), [rows, HIDDEN]), 1 / Math.sqrt(rows))
  const inputs = (l: number) => (l === 0 ? ATOM_FEATURES : HIDDEN)
  const ls = Array.from({ length: LAYERS }, (_, l) => l)
  return {
    self: ls.map((l) => w('self', l, inputs(l))),
    single: ls.map((l) => w('single', l, inputs(l))),
    double: ls.map((l) => w('double', l, inputs(l))),
    bias: ls.map(() => zeros([HIDDEN])),
    out: mul(
      normal(keyFromPath(0, 'molecules/init', seed, 'out'), [LAYERS * HIDDEN, 1]),
      0.1 / Math.sqrt(LAYERS * HIDDEN),
    ),
    outBias: zeros([1]),
  }
}

export type Setup = { split: SplitKind; steps: number; rate: number; seed: number }
export type Checkpoint = {
  step: number
  trainRmse: number
  testRmse: number
  /** Predicted properties of the test molecules. */
  predictTest: number[]
  /** Per-atom outputs of every test molecule (their sum is the prediction). */
  atomsTest: number[][]
}

/** Full-batch Adam on the mean squared error of the molecule predictions, with checkpoints. */
export function* gnnRun(setup: Setup): Generator<Checkpoint> {
  const { train, test } = splitOf(setup.split)
  const trainBatch = batchOf(train.map((i) => MOLECULES[i]))
  const testBatch = batchOf(test.map((i) => MOLECULES[i]))
  const yTrain = tensor(train.map((i) => [MOLECULES[i].property]))
  const yTest = test.map((i) => MOLECULES[i].property)
  const predict = (p: Params, b: Batch) => globalPool(atomOutputs(p, b), b.batch, 'sum', b.graphs)
  const run = iterate(
    minimizer(
      (p) => mse(predict(p as Params, trainBatch), yTrain),
      init(setup.seed),
      adam({ learningRate: setup.rate }),
    ),
    { maxSteps: setup.steps },
  )
  for (const { t: step, state } of run) {
    const last = step >= setup.steps || !Number.isFinite(state.value)
    if (step % EVERY === 0 || last) {
      const atoms = toFlat(atomOutputs(state.params as Params, testBatch))
      const predictTest: number[] = new Array(test.length).fill(0)
      const atomsTest: number[][] = test.map(() => [])
      atoms.forEach((a, v) => {
        predictTest[testBatch.batch[v]] += a
        atomsTest[testBatch.batch[v]].push(a)
      })
      yield {
        step,
        trainRmse: Math.sqrt(state.value),
        testRmse: rmse(predictTest, yTest),
        predictTest,
        atomsTest,
      }
    }
    if (last) return
  }
}
