/**
 * A random survival forest (Ishwaran et al. 2008) composed from omai-engine calls: every tree is grown on a bootstrap
 * sample, each split is the candidate with the largest log-rank statistic (`logRankTest`) among a few random
 * thresholds of a few random features, and each leaf keeps the Nelson-Aalen cumulative hazard (`nelsonAalen`) of its
 * in-bag subjects. The forest averages the leaves' cumulative hazards. Leaves are stored on a fixed time grid, so a
 * prediction for a new subject is an average of vectors and is cheap enough for a drag.
 *
 * Stands in for a missing engine estimator, `randomSurvivalForest` in omai-engine/survival (OMAI_ENGINE_GAPS.md,
 * survival-and-time-to-event-learning-1).
 */
import { Generator, keyFromPath } from 'omai-engine/random'
import {
  type BaselineHazard,
  concordanceIndex,
  coxData,
  coxPh,
  coxPredictSurvival,
  integratedBrierScore,
  logRankTest,
  nelsonAalen,
} from 'omai-engine/survival'
import { toFlat } from 'omai-engine/tensor'
import { simulateCohort, trueSurvival } from './cohorts'

/** One node of a survival tree: a split (feature, threshold, children) or a leaf (its cumulative hazard on the grid). */
export interface SurvivalNode {
  readonly feature: number
  readonly threshold: number
  readonly left: number
  readonly right: number
  /** The leaf's Nelson-Aalen cumulative hazard at every grid time (empty for a split). */
  readonly hazard: number[]
  /** In-bag subjects in the node and events among them. */
  readonly size: number
  readonly events: number
  /** The log-rank chi-squared statistic of the chosen split (0 for a leaf). */
  readonly statistic: number
}

/** Hyperparameters of {@link randomSurvivalForest}. */
export interface ForestOptions {
  readonly trees: number
  /** Features tried at each split. */
  readonly mtry: number
  /** Smallest number of subjects in a child. */
  readonly minLeaf: number
  /** Random thresholds tried per feature (randomForestSRC's nsplit). */
  readonly nsplit: number
  readonly seed: number
}

/** A fitted forest: its trees, the time grid of the leaf hazards and the in-bag counts of every subject in every tree. */
export interface SurvivalForest {
  readonly trees: SurvivalNode[][]
  readonly grid: number[]
  /** inBag[b][i]: how many times subject i was drawn for tree b. */
  readonly inBag: number[][]
}

function stepOnGrid(times: readonly number[], values: readonly number[], grid: readonly number[]): number[] {
  return grid.map((t) => {
    let v = 0
    for (let k = 0; k < times.length && (times[k] ?? Infinity) <= t; k++) v = values[k] ?? v
    return v
  })
}

/** Grow one tree on the given rows (with repeats, from the bootstrap) and return its nodes, root first. */
export function growSurvivalTree(
  x: readonly (readonly number[])[],
  time: readonly number[],
  event: readonly number[],
  rows: readonly number[],
  grid: readonly number[],
  options: Omit<ForestOptions, 'trees' | 'seed'>,
  g: Generator,
): SurvivalNode[] {
  const p = x[0]?.length ?? 0
  const nodes: SurvivalNode[] = []
  const leaf = (r: readonly number[]): SurvivalNode => {
    const ev = r.reduce((a, i) => a + (event[i] ?? 0), 0)
    const hazard =
      ev > 0
        ? (() => {
            const na = nelsonAalen(
              r.map((i) => time[i] ?? 0),
              r.map((i) => event[i] ?? 0),
            )
            return stepOnGrid(na.time, na.cumulativeHazard, grid)
          })()
        : grid.map(() => 0)
    return { feature: -1, threshold: 0, left: -1, right: -1, hazard, size: r.length, events: ev, statistic: 0 }
  }
  const grow = (r: readonly number[]): number => {
    const id = nodes.length
    const ev = r.reduce((a, i) => a + (event[i] ?? 0), 0)
    nodes.push(leaf(r))
    if (r.length < 2 * options.minLeaf || ev === 0) return id
    const features = toFlat(g.permutation(p)).slice(0, Math.min(p, options.mtry))
    let best = { statistic: 0, feature: -1, threshold: 0 }
    const t = r.map((i) => time[i] ?? 0)
    const d = r.map((i) => event[i] ?? 0)
    for (const f of features) {
      const values = r.map((i) => x[i]?.[f] ?? 0)
      const picks = toFlat(g.integers(0, r.length, [options.nsplit]))
      for (const pick of picks) {
        const threshold = values[pick] ?? 0
        const group = values.map((v) => (v <= threshold ? 0 : 1))
        const left = group.filter((s) => s === 0).length
        if (left < options.minLeaf || r.length - left < options.minLeaf) continue
        const statistic = logRankTest(t, d, group).statistic
        if (statistic > best.statistic) best = { statistic, feature: f, threshold }
      }
    }
    if (best.feature < 0) return id
    const leftRows = r.filter((i) => (x[i]?.[best.feature] ?? 0) <= best.threshold)
    const rightRows = r.filter((i) => (x[i]?.[best.feature] ?? 0) > best.threshold)
    const left = grow(leftRows)
    const right = grow(rightRows)
    nodes[id] = {
      ...nodes[id]!,
      feature: best.feature,
      threshold: best.threshold,
      left,
      right,
      hazard: [],
      statistic: best.statistic,
    }
    return id
  }
  grow(rows)
  return nodes
}

/** The leaf a subject falls in. */
export function leafOf(tree: readonly SurvivalNode[], x: readonly number[]): SurvivalNode {
  let node = tree[0]!
  while (node.feature >= 0) node = tree[(x[node.feature] ?? 0) <= node.threshold ? node.left : node.right]!
  return node
}

/** Fit the forest: bootstrap samples drawn from omai's seeded generator, one tree per sample. */
export function randomSurvivalForest(
  x: readonly (readonly number[])[],
  time: readonly number[],
  event: readonly number[],
  grid: readonly number[],
  options: ForestOptions,
  progress: (fraction: number) => void = () => {},
): SurvivalForest {
  const n = time.length
  const trees: SurvivalNode[][] = []
  const inBag: number[][] = []
  for (let b = 0; b < options.trees; b++) {
    const g = new Generator(keyFromPath(options.seed, 11, b))
    const rows = toFlat(g.integers(0, n, [n]))
    const counts = new Array<number>(n).fill(0)
    for (const i of rows) counts[i] = (counts[i] ?? 0) + 1
    trees.push(growSurvivalTree(x, time, event, rows, grid, options, g))
    inBag.push(counts)
    progress((b + 1) / options.trees)
  }
  return { trees, grid: [...grid], inBag }
}

/** The forest's cumulative hazard on its grid for a subject: the average of the leaves it falls in (only the trees given). */
export function forestHazard(forest: SurvivalForest, x: readonly number[], use?: (b: number) => boolean): number[] {
  const total = forest.grid.map(() => 0)
  let count = 0
  forest.trees.forEach((tree, b) => {
    if (use !== undefined && !use(b)) return
    const h = leafOf(tree, x).hazard
    for (let k = 0; k < total.length; k++) total[k] = (total[k] ?? 0) + (h[k] ?? 0)
    count++
  })
  return total.map((v) => (count > 0 ? v / count : Number.NaN))
}

/**
 * Out-of-bag Harrell's C (omai's `concordanceIndex`): each subject's risk is the sum of its out-of-bag ensemble
 * cumulative hazard over the grid (Ishwaran's ensemble mortality), using only the trees that did not see it.
 */
export function outOfBagConcordance(
  forest: SurvivalForest,
  x: readonly (readonly number[])[],
  time: readonly number[],
  event: readonly number[],
): number {
  const mortality = x.map((row, i) => {
    const h = forestHazard(forest, row, (b) => (forest.inBag[b]?.[i] ?? 0) === 0)
    return h.reduce((a, v) => a + v, 0)
  })
  const keep = mortality.map((m) => Number.isFinite(m))
  return concordanceIndex(
    time.filter((_, i) => keep[i]),
    event.filter((_, i) => keep[i]),
    mortality.filter((_, i) => keep[i]),
  ).concordance
}

/** Input of {@link forestStudy}. */
export interface ForestStudyInput {
  readonly n: number
  readonly trees: number
  readonly minLeaf: number
  readonly mtry: number
  readonly seed: number
}

/** Result of {@link forestStudy}: the forest, a Cox fit to the same data and their scores on a fresh test cohort. */
export interface ForestStudyResult {
  readonly forest: SurvivalForest
  readonly cox: { beta: number[]; baseline: BaselineHazard[] }
  readonly train: { x: number[][]; event: number[] }
  /** Integrated Brier score on the test cohort over 0.5 to 10 years (lower is better). */
  readonly ibs: { forest: number; cox: number; truth: number }
  readonly oobConcordance: number
}

/** The time grid of the forest's leaf hazards: 0 to 15 years in steps of 0.25. */
export const FOREST_GRID = Array.from({ length: 61 }, (_, k) => k * 0.25)

/** Grow the forest on the crossing-hazards cohort, fit Cox to it, and score both on a test cohort of the same size. */
export function forestStudy(
  input: ForestStudyInput,
  progress: (fraction: number) => void = () => {},
): ForestStudyResult {
  const train = simulateCohort({ n: input.n, scenario: 'crossing', censoringRate: 0.05, seed: input.seed })
  const test = simulateCohort({ n: input.n, scenario: 'crossing', censoringRate: 0.05, seed: input.seed + 1000 })
  const forest = randomSurvivalForest(
    train.x,
    train.time,
    train.event,
    FOREST_GRID,
    { trees: input.trees, mtry: input.mtry, minLeaf: input.minLeaf, nsplit: 10, seed: input.seed },
    (f) => progress(0.9 * f),
  )
  const cox = coxPh(coxData(train.time, train.event, train.x))
  // Horizons 0.5, 1, ..., 10 years; on the forest grid they are every second point from index 2.
  const horizons = Array.from({ length: 20 }, (_, k) => 0.5 + 0.5 * k)
  const onGrid = horizons.map((h) => Math.round(h / 0.25))
  const forestCurves = test.x.map((row) => {
    const h = forestHazard(forest, row)
    return onGrid.map((k) => Math.exp(-(h[k] ?? 0)))
  })
  const ibs = {
    forest: integratedBrierScore(test.time, test.event, forestCurves, horizons),
    cox: integratedBrierScore(
      test.time,
      test.event,
      test.x.map((row) => coxPredictSurvival(cox, row, horizons)),
      horizons,
    ),
    truth: integratedBrierScore(
      test.time,
      test.event,
      test.x.map((row) => trueSurvival('crossing', row, horizons)),
      horizons,
    ),
  }
  const oobConcordance = outOfBagConcordance(forest, train.x, train.time, train.event)
  progress(1)
  return {
    forest,
    cox: {
      beta: [...cox.beta],
      baseline: cox.baseline.map((b) => ({ ...b, time: [...b.time], cumulativeHazard: [...b.cumulativeHazard] })),
    },
    train: { x: train.x, event: train.event },
    ibs,
    oobConcordance,
  }
}
