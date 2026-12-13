/**
 * The study behind `CalibrationSampleFits`, run in the site's stage worker: draw a seeded calibration set and a test
 * set from a beta situation, fit beta, logistic (Platt) and isotonic calibration on the calibration set, and score
 * every map on the test set. Plain arrays in and out.
 */

import { betaCalibration, isotonicCalibration, plattScaling, type Calibrator } from 'omai-engine/learn'
import { brierScoreLoss, calibrationCurve, logLoss } from 'omai-engine/metrics'
import { toFlat } from 'omai-engine/tensor'
import { SCORE_GRID, posteriorAt, sampleScores, trueBetaMap, type BetaMap, type Situation } from '../_shared/betaScores'

/** The study's settings: the situation, the calibration-set size and the seed. */
export type FitsInput = Situation & {
  readonly n: number
  readonly seed: number
}

/** The four ways of turning a score into a probability that the figure compares, and the truth. */
export const METHODS = ['raw', 'logistic', 'beta', 'isotonic', 'truth'] as const
export type Method = (typeof METHODS)[number]

/** One reliability diagram: mean forecast and observed frequency of each non-empty bin. */
export interface Reliability {
  readonly x: number[]
  readonly y: number[]
}

/** What the figure draws. */
export interface Fits {
  /** The calibration set. */
  readonly scores: number[]
  readonly labels: number[]
  /** Each map on {@link SCORE_GRID} (raw is the identity; truth the posterior). */
  readonly maps: Record<Method, number[]>
  /** The fitted beta parameters and the true ones. */
  readonly fitted: BetaMap
  readonly truth: BetaMap
  /** Test log loss (nats) and Brier score of each method. */
  readonly logLoss: Record<Method, number>
  readonly brier: Record<Method, number>
  /** Test reliability diagrams, ten equal-width bins. */
  readonly reliability: Record<Method, Reliability>
  /** The test-set size. */
  readonly nTest: number
}

const N_TEST = 20000

/**
 * Fit and score the three calibrators.
 *
 * @param input - The situation, the calibration-set size and the seed.
 * @param progress - Called with the share done.
 * @returns The maps, parameters, test scores and reliability diagrams.
 */
export function betaFits(input: FitsInput, progress: (fraction: number) => void): Fits {
  const { n, seed } = input
  const cal = sampleScores(input, n, seed, 0)
  const test = sampleScores(input, N_TEST, seed, 1)
  progress(0.3)

  // A fit can fail on a tiny calibration set (all one class, or separable scores): its map is then missing (NaN).
  const fit = (f: () => Calibrator): Calibrator | undefined => {
    try {
      return f()
    } catch {
      return undefined
    }
  }
  const beta = fit(() => betaCalibration(cal.scores, cal.labels))
  const logistic = fit(() => plattScaling(cal.scores, cal.labels))
  const isotonic = fit(() => isotonicCalibration(cal.scores, cal.labels))
  progress(0.6)

  const apply = (c: Calibrator | undefined, s: number[]) => (c ? toFlat(c.predict(s)) : s.map(() => Number.NaN))
  const on = (s: number[]): Record<Method, number[]> => ({
    raw: s,
    logistic: apply(logistic, s),
    beta: apply(beta, s),
    isotonic: apply(isotonic, s),
    truth: posteriorAt(input, s),
  })
  const maps = on(SCORE_GRID)
  const predicted = on(test.scores)
  progress(0.8)

  const score = (metric: (p: number[]) => number) =>
    Object.fromEntries(
      METHODS.map((m) => [m, predicted[m].some((v) => !Number.isFinite(v)) ? Number.NaN : metric(predicted[m])]),
    ) as Record<Method, number>
  const reliability = Object.fromEntries(
    METHODS.map((m) => {
      if (predicted[m].some((v) => !Number.isFinite(v))) return [m, { x: [], y: [] }]
      const c = calibrationCurve(test.labels, predicted[m], { nBins: 10 })
      return [m, { x: toFlat(c.probPred), y: toFlat(c.probTrue) }]
    }),
  ) as Record<Method, Reliability>
  const fitted = beta ? (beta.params as unknown as BetaMap) : { a: Number.NaN, b: Number.NaN, c: Number.NaN }
  progress(1)
  return {
    scores: cal.scores,
    labels: cal.labels,
    maps,
    fitted: { a: fitted.a, b: fitted.b, c: fitted.c },
    truth: trueBetaMap(input),
    logLoss: score((p) => logLoss(test.labels, p, { labels: [0, 1] }).estimate.value),
    brier: score((p) => brierScoreLoss(test.labels, p).estimate.value),
    reliability,
    nTest: N_TEST,
  }
}
