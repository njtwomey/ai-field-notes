/**
 * Pedagogical rule extraction from a network on two moons, in the stage worker. A multilayer perceptron (omai
 * `mlpClassifier`) is trained on a few noisy two-moons rows. Query inputs are drawn from a kernel density model of
 * those rows (`drawQueries`: TREPAN's independent marginals or the joint density), labelled by the network, and a
 * CART tree of a fixed depth (omai `decisionTreeClassifier`) is grown on the labelled training rows and the first
 * `b` queries, for budgets b from 0 to 6400. Fidelity to the network (omai `fidelity`) is measured on fresh draws from
 * the data distribution and on uniform points over the plotting window, averaged over three query samples.
 */
import { fidelity } from 'omai-engine/explain'
import { mlpClassifier } from 'omai-engine/learn'
import { keyFromPath, uniform } from 'omai-engine/random'
import { type Tensor, toFlat } from 'omai-engine/tensor'
import { type LeafBox, leafBoxes } from 'omai-engine/rules'
import { decisionTreeClassifier } from 'omai-engine/trees'
import { drawQueries, type QueryModel } from '../_shared/query-surrogate'
import { MOONS_X, MOONS_Y, moonRows, predictionGrid, type Rows } from '../_shared/rule-boxes'

export interface QueryInput {
  readonly nTrain: number
  readonly noise: number
  readonly depth: number
  readonly model: QueryModel
  readonly epochs: number
  readonly rate: number
  readonly seed: number
}

/** The extracted tree at one query budget. */
export interface QueryBudget {
  readonly budget: number
  /** Mean fidelity over the query samples, on data draws and on uniform points in the window. */
  readonly fidelityData: number
  readonly fidelityWindow: number
  /** The leaves of the tree from the first query sample. */
  readonly boxes: LeafBox[]
}

export interface QueryResult {
  readonly input: QueryInput
  readonly train: Rows
  readonly gx: number[]
  readonly gy: number[]
  /** The network's probability of class 1 on the grid, row-major with y outer. */
  readonly prob: number[]
  readonly netAccuracy: number
  readonly budgets: QueryBudget[]
  /** The first query sample (the largest budget), as x and y coordinates. */
  readonly qx: number[]
  readonly qy: number[]
}

export const BUDGETS = [0, 50, 100, 200, 400, 800, 1600, 3200, 6400]
const REPEATS = 3
const N_TEST = 2000
const NX = 61
const NY = 41

const labelsOf = (t: Tensor) => Array.from(toFlat(t), Number)

/** Train the network, draw the queries and extract a tree at every budget. */
export function extractByQueries(input: QueryInput, progress: (fraction: number) => void): QueryResult {
  const { nTrain, noise, depth, model, epochs, rate, seed } = input
  const train = moonRows(seed, 1, nTrain, noise)
  const test = moonRows(seed, 2, N_TEST, noise)
  const u = toFlat(uniform(keyFromPath(seed, 'window'), [N_TEST, 2]))
  const window = Array.from({ length: N_TEST }, (_, i) => [
    MOONS_X[0] + (MOONS_X[1] - MOONS_X[0]) * u[2 * i],
    MOONS_Y[0] + (MOONS_Y[1] - MOONS_Y[0]) * u[2 * i + 1],
  ])
  const net = mlpClassifier({ hidden: [16, 16], activation: 'tanh', epochs, learningRate: rate }).fit(
    { x: train.x, y: train.y },
    { key: keyFromPath(seed, 'network') },
  )
  const predict = net.predict
  if (!predict) throw new Error('extractByQueries: the network has no predict')
  const label = (rows: number[][]) => (rows.length === 0 ? [] : labelsOf(predict(rows)))
  const yTrain = label(train.x)
  const yTest = label(test.x)
  const yWindow = label(window)
  const grid = predictionGrid(MOONS_X, MOONS_Y, NX, NY)
  const proba = net.predictProba
  const p = proba ? toFlat(proba(grid.rows)) : new Float64Array(2 * grid.rows.length)
  const prob = Array.from({ length: grid.rows.length }, (_, i) => p[2 * i + 1])
  progress(0.2)

  const largest = BUDGETS[BUDGETS.length - 1]
  const samples = Array.from({ length: REPEATS }, (_, r) => {
    const q = drawQueries(train.x, largest, model, keyFromPath(seed, 'queries', r))
    return { q, y: label(q) }
  })
  const budgets: QueryBudget[] = BUDGETS.map((b, k) => {
    let fd = 0
    let fw = 0
    let boxes: LeafBox[] = []
    samples.forEach((s, r) => {
      const x = [...train.x, ...s.q.slice(0, b)]
      const y = [...yTrain, ...s.y.slice(0, b)]
      const tree = decisionTreeClassifier({ maxDepth: depth }).fit({ x, y })
      fd += fidelity(yTest, labelsOf(tree.predict(test.x)), 'classification') / REPEATS
      fw += fidelity(yWindow, labelsOf(tree.predict(window)), 'classification') / REPEATS
      if (r === 0) boxes = leafBoxes(tree.params)
    })
    progress(0.2 + (0.8 * (k + 1)) / BUDGETS.length)
    return { budget: b, fidelityData: fd, fidelityWindow: fw, boxes }
  })
  return {
    input,
    train,
    gx: grid.gx,
    gy: grid.gy,
    prob,
    netAccuracy: fidelity(test.y, yTest, 'classification'),
    budgets,
    qx: samples[0].q.map((r) => r[0]),
    qy: samples[0].q.map((r) => r[1]),
  }
}
