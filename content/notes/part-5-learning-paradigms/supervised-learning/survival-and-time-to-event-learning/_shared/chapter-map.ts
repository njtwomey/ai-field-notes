/**
 * The study behind the figure of the survival-learning overview: one simulated cohort under a scenario of
 * `cohorts.ts`, a linear Cox model (omai-engine's `coxPh`) and a random survival forest (`forest.ts`) fitted to it,
 * and both scored on a fresh test cohort beside the true survival curves, with omai-engine's `concordanceIndex`
 * (Harrell's C) and `integratedBrierScore`. It shows which scenarios a linear predictor with proportional hazards
 * fits and which need a flexible model.
 */
import {
  type BaselineHazard,
  concordanceIndex,
  coxData,
  coxPh,
  coxPredictSurvival,
  integratedBrierScore,
} from 'omai-engine/survival'
import { type Scenario, simulateCohort, trueSurvival } from './cohorts'
import { FOREST_GRID, forestHazard, randomSurvivalForest, type SurvivalForest } from './forest'

/** Input of {@link mapStudy}. */
export interface MapStudyInput {
  readonly scenario: Scenario
  readonly n: number
  readonly trees: number
  /** Rate of the exponential censoring time (per year). */
  readonly censoringRate: number
  readonly seed: number
}

/** Test scores of one model: Harrell's C of its risk (higher is better) and its integrated Brier score (lower is better). */
export interface ModelScores {
  readonly concordance: number
  readonly ibs: number
}

/** Result of {@link mapStudy}. */
export interface MapStudyResult {
  readonly forest: SurvivalForest
  readonly cox: { beta: number[]; baseline: BaselineHazard[] }
  readonly train: { x: number[][]; event: number[] }
  /** Share of the training cohort that is censored. */
  readonly censored: number
  readonly scores: { readonly cox: ModelScores; readonly forest: ModelScores; readonly truth: ModelScores }
}

/** Horizons of the integrated Brier score and of the risk summary (0.5 to 10 years); on the forest grid, every second point from index 2. */
export const MAP_HORIZONS = Array.from({ length: 20 }, (_, k) => 0.5 + 0.5 * k)
const ON_GRID = MAP_HORIZONS.map((h) => Math.round(h / (FOREST_GRID[1] ?? 0.25)))

/** A risk score from survival curves on the horizons: the summed cumulative hazard (Ishwaran's ensemble mortality). */
const mortality = (curves: readonly (readonly number[])[]) =>
  curves.map((s) => s.reduce((a, v) => a - Math.log(Math.max(v, 1e-12)), 0))

/** Score survival curves (one row per test subject, on {@link MAP_HORIZONS}) against a test cohort. */
function score(time: readonly number[], event: readonly number[], curves: number[][]): ModelScores {
  return {
    concordance: concordanceIndex([...time], [...event], mortality(curves)).concordance,
    ibs: integratedBrierScore([...time], [...event], curves, MAP_HORIZONS),
  }
}

/** Fit a linear Cox model and a random survival forest to one cohort and score both and the truth on a test cohort. */
export function mapStudy(input: MapStudyInput, progress: (fraction: number) => void = () => {}): MapStudyResult {
  const { scenario, n, trees, censoringRate, seed } = input
  const train = simulateCohort({ n, scenario, censoringRate, seed })
  const test = simulateCohort({ n, scenario, censoringRate, seed: seed + 1000 })
  const forest = randomSurvivalForest(
    train.x,
    train.time,
    train.event,
    FOREST_GRID,
    { trees, mtry: 2, minLeaf: 15, nsplit: 10, seed },
    (f) => progress(0.9 * f),
  )
  const cox = coxPh(coxData(train.time, train.event, train.x))
  const forestCurves = test.x.map((row) => {
    const h = forestHazard(forest, row)
    return ON_GRID.map((k) => Math.exp(-(h[k] ?? 0)))
  })
  const scores = {
    cox: score(
      test.time,
      test.event,
      test.x.map((row) => coxPredictSurvival(cox, row, MAP_HORIZONS)),
    ),
    forest: score(test.time, test.event, forestCurves),
    truth: score(
      test.time,
      test.event,
      test.x.map((row) => trueSurvival(scenario, row, MAP_HORIZONS)),
    ),
  }
  progress(1)
  return {
    forest,
    cox: {
      beta: [...cox.beta],
      baseline: cox.baseline.map((b) => ({ ...b, time: [...b.time], cumulativeHazard: [...b.cumulativeHazard] })),
    },
    train: { x: train.x, event: train.event },
    censored: 1 - train.event.reduce((a, b) => a + b, 0) / n,
    scores,
  }
}
