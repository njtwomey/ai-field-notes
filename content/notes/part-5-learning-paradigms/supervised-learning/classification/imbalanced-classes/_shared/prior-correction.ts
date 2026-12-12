/**
 * The study behind the calibration-under-imbalance figure: a classifier trained on a rebalanced sample (logistic
 * regression with balanced class weights, logistic regression on a random undersample, or a balanced random forest)
 * scored on a test sample at the deployment prevalence, before and after the analytic prior correction and after
 * Platt scaling and isotonic regression fitted on a held-out calibration sample. Pure computation on engine calls,
 * run in the stage worker by prior-correction.stage.ts.
 */
import { gaussianClasses } from 'omai-engine/datasets'
import { balancedRandomForestClassifier } from 'omai-engine/ensembles'
import { isotonicCalibration, plattScaling } from 'omai-engine/learn'
import { randomUnderSampler } from 'omai-engine/learn/preprocessing'
import { linearModel } from 'omai-engine/linear'
import { brierScoreLoss, calibrationCurve, expectedCalibrationError, rocAucScore } from 'omai-engine/metrics'
import { keyFromPath } from 'omai-engine/random'
import { fromStorage, type Tensor, toFlat } from 'omai-engine/tensor'

/** How the training sample was rebalanced. */
export type Rebalancing = 'weights' | 'undersample' | 'forest'

/** The four probability estimates the figure compares. */
export type Estimate = 'raw' | 'corrected' | 'platt' | 'isotonic'
export const ESTIMATES: readonly Estimate[] = ['raw', 'corrected', 'platt', 'isotonic']

/** The figure's settings. */
export interface CalibrationStudyInput {
  readonly rebalancing: Rebalancing
  /** Negatives per positive, n₀ / n₁, in every sample. */
  readonly ratio: number
  /** Positives in the training sample. */
  readonly positives: number
  /** Positives in the held-out calibration sample. */
  readonly calibrationPositives: number
  /** Reliability bins and their placement. */
  readonly bins: number
  readonly strategy: 'uniform' | 'quantile'
  readonly seed: number
}

/** One estimate's reliability curve and test-set scores. */
export interface EstimateSummary {
  readonly predicted: number[]
  readonly observed: number[]
  readonly counts: number[]
  readonly ece: number
  readonly brier: number
  readonly auroc: number
}

/** Everything the figure draws and reads out. */
export interface CalibrationStudy {
  /** The odds factor of the rebalancing, κ = n₀ / n₁. */
  readonly kappa: number
  readonly prevalence: number
  readonly estimates: Record<Estimate, EstimateSummary>
  /** Platt's map in the note's convention p = σ(a z + b), z the logit of the raw output. */
  readonly platt: { readonly a: number; readonly b: number }
  /** The distortion curve P(y = 1 | q) = q / (q + κ(1 − q)) on a grid of q. */
  readonly theory: { readonly q: number[]; readonly p: number[] }
}

/** Separation of the class means and the size of the test sample. */
const SEPARATION = 2
const TEST_POSITIVES = 500
/** Raw outputs are clipped to [EPS, 1 − EPS] before taking logits (forest votes can be exactly 0 or 1). */
const EPS = 1e-4

function twoClasses(seed: number, part: number, n0: number, n1: number) {
  const g = gaussianClasses(keyFromPath(seed, 9, part), {
    means: [
      [-1, 0],
      [1, 0],
    ],
    separation: SEPARATION,
    n: [n0, n1],
  })
  const x = fromStorage(Float64Array.from(toFlat(g.data.x)), [n0 + n1, 2], 'float64')
  return { x, y: Array.from(toFlat(g.data.y), Number) }
}

const logit = (q: number) => {
  const c = Math.min(1 - EPS, Math.max(EPS, q))
  return Math.log(c / (1 - c))
}

/** The positive-class column of an [n, 2] probability tensor. */
function positiveColumn(p: Tensor): number[] {
  const flat = toFlat(p)
  return Array.from({ length: flat.length / 2 }, (_, i) => flat[2 * i + 1])
}

/** The positive-class probabilities of a fitted classifier. */
function probabilitiesOf(fit: { predictProba?: (x: Tensor) => Tensor }): (x: Tensor) => number[] {
  const proba = fit.predictProba
  if (!proba) throw new Error('calibrationStudy: the model gives no probabilities')
  return (rows) => positiveColumn(proba(rows))
}

/** A model fitted on the rebalanced training sample, as a map from features to its raw P(y = 1). */
function trainRebalanced(rebalancing: Rebalancing, x: Tensor, y: number[], seed: number): (x: Tensor) => number[] {
  const n1 = y.reduce((a, b) => a + b, 0)
  const n0 = y.length - n1
  switch (rebalancing) {
    case 'weights': {
      // Balanced class weights n / (2 n_c): the positives weigh κ = n₀ / n₁ times as much as the negatives.
      const weights = y.map((v) => y.length / (2 * (v === 1 ? n1 : n0)))
      const fit = linearModel({ family: 'binomial', alpha: 1e-4 }).fit({ x, y, weights })
      return probabilitiesOf(fit)
    }
    case 'undersample': {
      const r = randomUnderSampler().fitResample({ x, y }, { key: keyFromPath(seed, 10) })
      const fit = linearModel({ family: 'binomial', alpha: 1e-4 }).fit({ x: r.x, y: Array.from(toFlat(r.y), Number) })
      return probabilitiesOf(fit)
    }
    case 'forest': {
      const fit = balancedRandomForestClassifier({ nEstimators: 100, minSamplesLeaf: 3 }).fit(
        { x, y },
        { key: keyFromPath(seed, 11) },
      )
      return probabilitiesOf(fit)
    }
  }
}

/**
 * Train, correct and recalibrate, and summarise each estimate on the test sample.
 *
 * @param input - The settings.
 * @param progress - Called with the share of the work done.
 * @returns The reliability curves, scores and fitted maps.
 */
export function calibrationStudy(
  input: CalibrationStudyInput,
  progress: (fraction: number) => void = () => {},
): CalibrationStudy {
  const { rebalancing, ratio, positives, calibrationPositives, bins, strategy, seed } = input
  const train = twoClasses(seed, 0, ratio * positives, positives)
  const held = twoClasses(seed, 1, ratio * calibrationPositives, calibrationPositives)
  const test = twoClasses(seed, 2, ratio * TEST_POSITIVES, TEST_POSITIVES)
  const kappa = ratio

  const model = trainRebalanced(rebalancing, train.x, train.y, seed)
  progress(0.5)
  const qHeld = model(held.x)
  const qTest = model(test.x)
  progress(0.8)

  const correct = (q: number) => q / (q + kappa * (1 - q))
  const platt = plattScaling(qHeld.map(logit), held.y)
  const isotonic = isotonicCalibration(qHeld, held.y)
  const probabilities: Record<Estimate, number[]> = {
    raw: qTest,
    corrected: qTest.map(correct),
    platt: Array.from(toFlat(platt.predict(qTest.map(logit)))),
    isotonic: Array.from(toFlat(isotonic.predict(qTest))),
  }

  const summarise = (p: number[]): EstimateSummary => {
    const c = calibrationCurve(test.y, p, { nBins: bins, strategy })
    return {
      predicted: Array.from(toFlat(c.probPred)),
      observed: Array.from(toFlat(c.probTrue)),
      counts: Array.from(toFlat(c.counts)),
      ece: expectedCalibrationError(test.y, p, { nBins: bins, strategy }).estimate.value,
      brier: brierScoreLoss(test.y, p).estimate.value,
      auroc: rocAucScore(test.y, p).estimate.value,
    }
  }
  const estimates = Object.fromEntries(ESTIMATES.map((e) => [e, summarise(probabilities[e])])) as Record<
    Estimate,
    EstimateSummary
  >
  progress(1)

  const q = Array.from({ length: 201 }, (_, i) => i / 200)
  return {
    kappa,
    prevalence: 1 / (1 + ratio),
    estimates,
    // The engine's map is p = 1 / (1 + exp(a s + b)); the note writes σ(a z + b), so both signs flip.
    platt: { a: -platt.params.a, b: -platt.params.b },
    theory: { q, p: q.map(correct) },
  }
}
