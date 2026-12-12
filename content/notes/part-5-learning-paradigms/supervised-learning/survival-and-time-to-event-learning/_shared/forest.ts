/**
 * Random survival forests for the survival-learning figures, on omai's `randomSurvivalForest` (Ishwaran et al. 2008):
 * bootstrap trees whose splits maximise the log-rank statistic over a few random thresholds of a few random features,
 * with a Nelson-Aalen cumulative hazard in each leaf. The worker returns the trees as plain arrays; `forestHazard`
 * reads them on the main thread, so a dragged subject's curve needs no refit.
 */
import {
  baselineHazardAt,
  type BaselineHazard,
  coxData,
  coxPh,
  coxPredictSurvival,
  type FittedSurvivalForest,
  integratedBrierScore,
  randomSurvivalForest,
  type SurvivalTree,
} from 'omai-engine/survival'
import { keyFromPath } from 'omai-engine/random'
import { toArray } from 'omai-engine/tensor'
import { simulateCohort, trueSurvival } from './cohorts'

/** A fitted forest as plain data: its trees and the time grid the figures draw its curves on. */
export interface SurvivalForest {
  readonly trees: readonly SurvivalTree[]
  readonly grid: number[]
}

/** Hyperparameters of {@link fitSurvivalForest}. */
export interface ForestOptions {
  readonly trees: number
  /** Features tried at each split. */
  readonly mtry: number
  /** Smallest number of subjects in a child. */
  readonly minLeaf: number
  readonly seed: number
}

/** Grow omai's random survival forest (10 random thresholds per feature, log-rank splits). */
export function fitSurvivalForest(
  x: readonly (readonly number[])[],
  time: readonly number[],
  event: readonly number[],
  options: ForestOptions,
): FittedSurvivalForest {
  return randomSurvivalForest({
    trees: options.trees,
    mtry: options.mtry,
    minLeaf: options.minLeaf,
    nsplit: 10,
  }).fit({ x: x.map((r) => [...r]), time: [...time], event: [...event] }, { key: keyFromPath(options.seed, 11) })
}

/** The leaf of a tree a subject falls in. */
function leafOf(tree: SurvivalTree, x: readonly number[]): number {
  let node = 0
  while ((tree.feature[node] ?? -1) >= 0)
    node =
      (x[tree.feature[node] ?? 0] ?? 0) <= (tree.threshold[node] ?? 0)
        ? (tree.left[node] ?? 0)
        : (tree.right[node] ?? 0)
  return node
}

/** The forest's cumulative hazard on its grid for a subject: the average over the trees of its leaf's Nelson-Aalen step. */
export function forestHazard(forest: SurvivalForest, x: readonly number[]): number[] {
  const total = forest.grid.map(() => 0)
  for (const tree of forest.trees) {
    const leaf = leafOf(tree, x)
    const baseline = [{ stratum: 0, time: tree.leafTime[leaf] ?? [], cumulativeHazard: tree.leafHazard[leaf] ?? [] }]
    forest.grid.forEach((t, k) => (total[k] = (total[k] ?? 0) + baselineHazardAt({ baseline }, t)))
  }
  return total.map((v) => (forest.trees.length > 0 ? v / forest.trees.length : Number.NaN))
}

/** The plain-data forest of a fitted one, for the worker to return. */
export const plainForest = (fitted: FittedSurvivalForest, grid: readonly number[]): SurvivalForest => ({
  trees: fitted.trees,
  grid: [...grid],
})

/** Survival curves of a fitted forest for each row of x at the given times. */
export const forestSurvival = (fitted: FittedSurvivalForest, x: readonly (readonly number[])[], times: number[]) =>
  toArray(
    fitted.survival(
      x.map((r) => [...r]),
      times,
    ),
  ) as number[][]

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

/** The time grid the figures draw the forest's curves on: 0 to 15 years in steps of 0.25. */
export const FOREST_GRID = Array.from({ length: 61 }, (_, k) => k * 0.25)

/** Grow the forest on the crossing-hazards cohort, fit Cox to it, and score both on a test cohort of the same size. */
export function forestStudy(
  input: ForestStudyInput,
  progress: (fraction: number) => void = () => {},
): ForestStudyResult {
  const train = simulateCohort({ n: input.n, scenario: 'crossing', censoringRate: 0.05, seed: input.seed })
  const test = simulateCohort({ n: input.n, scenario: 'crossing', censoringRate: 0.05, seed: input.seed + 1000 })
  const fitted = fitSurvivalForest(train.x, train.time, train.event, {
    trees: input.trees,
    mtry: input.mtry,
    minLeaf: input.minLeaf,
    seed: input.seed,
  })
  progress(0.9)
  const cox = coxPh(coxData(train.time, train.event, train.x))
  const horizons = Array.from({ length: 20 }, (_, k) => 0.5 + 0.5 * k)
  const forestCurves = forestSurvival(fitted, test.x, horizons)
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
  const oobConcordance = fitted.oobConcordance()
  progress(1)
  return {
    forest: plainForest(fitted, FOREST_GRID),
    cox: {
      beta: [...cox.beta],
      baseline: cox.baseline.map((b) => ({ ...b, time: [...b.time], cumulativeHazard: [...b.cumulativeHazard] })),
    },
    train: { x: train.x, event: train.event },
    ibs,
    oobConcordance,
  }
}
