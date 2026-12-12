/**
 * Rules from a random forest on two moons, in the stage worker. A random forest (omai `randomForestClassifier`) is
 * fitted to noisy two moons. The conditions of its nodes down to a depth are harvested, measured against the forest's
 * own predictions on the training rows, pruned by inTrees' leave-one-out rule and de-duplicated, then summarised into
 * an ordered rule list for a range of coverage thresholds (`../_shared/ensemble-rules`). Each list is applied with omai
 * `predictCounts` and scored by its fidelity to the forest and its accuracy (omai `fidelity`) on fresh draws.
 */
import { fidelity } from 'omai-engine/explain'
import { randomForestClassifier } from 'omai-engine/ensembles'
import { keyFromPath } from 'omai-engine/random'
import { argmaxOf, predictCounts } from 'omai-engine/rules'
import { type Tensor, toFlat } from 'omai-engine/tensor'
import {
  conditionKey,
  harvestConditions,
  type MeasuredCondition,
  measureCondition,
  pruneCondition,
  summariseConditions,
} from '../_shared/ensemble-rules'
import { flatRows, literalsBox, MOONS_X, MOONS_Y, moonRows, predictionGrid, type Rows } from '../_shared/rule-boxes'

export interface HarvestInput {
  readonly trees: number
  readonly depth: number
  /** Conditions are harvested from nodes at most this deep. */
  readonly maxLength: number
  /** inTrees' relative decay threshold for dropping a literal. */
  readonly decay: number
  readonly noise: number
  readonly seed: number
}

/** A rule of a summarised list, as a box with its class, the share of rows it captures and its error on them. */
export interface ListedBox {
  readonly lower: number[]
  readonly upper: number[]
  readonly label: number
  readonly captured: number
  readonly error: number
}

/** The list at one coverage threshold. */
export interface ThresholdList {
  readonly threshold: number
  readonly rules: ListedBox[]
  readonly defaultLabel: number
  readonly conditions: number
  readonly fidelity: number
  readonly accuracy: number
}

export interface HarvestResult {
  readonly input: HarvestInput
  readonly train: Rows
  readonly gx: number[]
  readonly gy: number[]
  /** The forest's probability of class 1 on the grid, row-major with y outer. */
  readonly prob: number[]
  readonly forestAccuracy: number
  /** Nodes in the forest, conditions harvested, and distinct conditions after pruning. */
  readonly nodes: number
  readonly harvested: number
  readonly distinct: number
  readonly lists: ThresholdList[]
}

export const THRESHOLDS = [0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.075, 0.1, 0.125, 0.15, 0.2, 0.25, 0.3]
const N_TRAIN = 300
const N_TEST = 2000
const NX = 61
const NY = 41
const CLASSES = [0, 1]

const labelsOf = (t: Tensor) => Array.from(toFlat(t), Number)

/** Fit the forest, harvest and prune its conditions and summarise them at every threshold. */
export function harvestForest(input: HarvestInput, progress: (fraction: number) => void): HarvestResult {
  const { trees, depth, maxLength, decay, noise, seed } = input
  const train = moonRows(seed, 1, N_TRAIN, noise)
  const test = moonRows(seed, 2, N_TEST, noise)
  const forest = randomForestClassifier({ nEstimators: trees, maxDepth: depth }).fit(
    { x: train.x, y: train.y },
    { key: keyFromPath(seed, 'forest') },
  )
  const fTrain = labelsOf(forest.predict(train.x))
  const fTest = labelsOf(forest.predict(test.x))
  const grid = predictionGrid(MOONS_X, MOONS_Y, NX, NY)
  const proba = forest.predictProba
  const p = proba ? toFlat(proba(grid.rows)) : new Float64Array(2 * grid.rows.length)
  const prob = Array.from({ length: grid.rows.length }, (_, i) => p[2 * i + 1])
  progress(0.3)

  const rows = { data: flatRows(train.x), d: 2 }
  const harvested = harvestConditions(forest.params.trees, maxLength)
  const seen = new Set<string>()
  const pool: MeasuredCondition[] = []
  for (const literals of harvested) {
    const pruned = pruneCondition(literals, rows, fTrain, CLASSES, decay)
    const key = conditionKey(pruned)
    if (seen.has(key)) continue
    seen.add(key)
    const m = measureCondition(pruned, rows, fTrain, CLASSES)
    if (m.covered > 0) pool.push(m)
  }
  progress(0.6)

  const testData = flatRows(test.x)
  const lists: ThresholdList[] = THRESHOLDS.map((threshold, k) => {
    const list = summariseConditions(pool, rows, fTrain, CLASSES, { minCoverage: threshold })
    const counts = predictCounts(list.model, testData)
    const pred = Array.from({ length: test.y.length }, (_, i) => CLASSES[argmaxOf(counts.subarray(2 * i, 2 * i + 2))])
    progress(0.6 + (0.4 * (k + 1)) / THRESHOLDS.length)
    const boxes = list.rules.map((r) => ({
      ...literalsBox(r.literals, 2),
      label: r.label,
      captured: r.captured,
      error: r.error,
    }))
    return {
      threshold,
      rules: boxes,
      defaultLabel: list.defaultLabel,
      conditions: boxes.reduce(
        (a, b) => a + b.lower.filter(Number.isFinite).length + b.upper.filter(Number.isFinite).length,
        0,
      ),
      fidelity: fidelity(fTest, pred, 'classification'),
      accuracy: fidelity(test.y, pred, 'classification'),
    }
  })
  return {
    input,
    train,
    gx: grid.gx,
    gy: grid.gy,
    prob,
    forestAccuracy: fidelity(test.y, fTest, 'classification'),
    nodes: forest.params.trees.reduce((a, t) => a + t.left.length, 0),
    harvested: harvested.length,
    distinct: pool.length,
    lists,
  }
}
