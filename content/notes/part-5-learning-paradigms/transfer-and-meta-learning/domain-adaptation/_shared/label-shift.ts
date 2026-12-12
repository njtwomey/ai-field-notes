/**
 * Label-shift estimation on three Gaussian classes, composed from engine calls. It serves the figure of
 * `label-shift-and-target-shift` (through `label-shift.stage.ts`).
 *
 * The three classes have unit-variance Gaussian class conditionals (engine `gaussianClasses`) with means at the corners
 * of an equilateral triangle whose side is `separation`. The labelled source has equal class shares and is drawn twice:
 * a training split fits a multinomial logistic regression (engine `multinomial`) and a validation split estimates its
 * confusion matrix. The unlabelled target has the class shares `targetShares`; with `drift` > 0 the mean of class 1
 * also moves towards class 2 by that many standard deviations, a conditional shift that breaks the label-shift
 * assumption. The classifier's probabilities are softmax(z / T) of its logits z (engine `softmaxRows`), so a temperature
 * T other than one makes them miscalibrated; with `recalibrate` a temperature is refitted on the validation split
 * (engine `temperatureScaling`) before the target is scored.
 *
 * Three estimates of the target class shares are compared:
 * - classify and count: the shares of the predicted labels on the target;
 * - black-box shift estimation: the confusion matrix inverted against those shares (engine `blackBoxShiftEstimate`);
 * - maximum likelihood by EM on the target probabilities (engine `emPriorAdjustment`).
 *
 * Their total-variation error (engine `totalVariation`) is averaged over repeated target samples of several sizes,
 * with the source and the classifier held fixed.
 */
import { gaussianClasses } from 'omai-engine/datasets'
import { totalVariation } from 'omai-engine/information'
import { blackBoxShiftEstimate, emPriorAdjustment, temperatureScaling } from 'omai-engine/learn'
import { multinomial, softmaxRows } from 'omai-engine/linear'
import { cond } from 'omai-engine/numerics/linalg'
import { keyFromPath } from 'omai-engine/random'
import { item, toFlat } from 'omai-engine/tensor'

/** Number of classes. */
export const K = 3

/** The three estimators, in the order of every array of estimates. */
export type Estimator = 'count' | 'bbse' | 'em'
export const ESTIMATORS: readonly { value: Estimator; label: string }[] = [
  { value: 'count', label: 'classify and count' },
  { value: 'bbse', label: 'BBSE' },
  { value: 'em', label: 'EM' },
]

/** Target sample sizes of the error sweep, and target samples drawn at each. */
export const SWEEP_SIZES = [50, 100, 200, 500, 1000, 2000]
const REPEATS = 25

/** The figure's settings. */
export interface LabelShiftInput {
  /** Distance between neighbouring class means, in standard deviations. */
  readonly separation: number
  /** Target class shares (normalised here). */
  readonly targetShares: readonly number[]
  /** Temperature T of the reported probabilities softmax(z / T). */
  readonly temperature: number
  /** Refit a temperature on the source validation split before scoring the target. */
  readonly recalibrate: boolean
  /** Shift of the target mean of class 1 towards class 2, in standard deviations (0: pure label shift). */
  readonly drift: number
  /** Rows in each of the two source splits. */
  readonly sourceSize: number
  /** Rows in the target sample whose estimates are shown. */
  readonly targetSize: number
  readonly seed: number
  /** Points at which to report the predicted class (decision regions). */
  readonly grid: number[][]
}

/** Everything the figure draws and reads out. */
export interface LabelShiftStudy {
  /** The normalised target shares, and the class shares of the drawn target sample. */
  readonly truth: number[]
  readonly sampleShares: number[]
  /** The source shares (validation split). */
  readonly sourceShares: number[]
  /** Each estimator's target shares, in the order of `ESTIMATORS`. */
  readonly estimates: number[][]
  /** The condition number of the estimated joint confusion matrix. */
  readonly condition: number
  /** The refitted temperature, or null without recalibration. */
  readonly fittedTemperature: number | null
  readonly emIterations: number
  /** Predicted class at each grid point. */
  readonly gridClass: number[]
  /** Up to 300 target rows with their hidden labels, for the scatter. */
  readonly targetX: number[][]
  readonly targetY: number[]
  /** Mean total-variation error of each estimator at each size of `SWEEP_SIZES`. */
  readonly sweep: number[][]
}

/** Class means on an equilateral triangle of side `separation`; `drift` moves class 1 towards class 2. */
function means(separation: number, drift: number): number[][] {
  const h = (separation * Math.sqrt(3)) / 2
  return [
    [-separation / 2 + drift, 0],
    [separation / 2, 0],
    [0, h],
  ]
}

/** One labelled sample: rows and labels. */
function sample(seed: number, part: number, repeat: number, n: number, shares: readonly number[], m: number[][]) {
  const g = gaussianClasses(keyFromPath(seed, part, repeat), { means: m, n, classWeights: shares, sd: 1 })
  const flat = toFlat(g.data.x)
  const x = Array.from({ length: flat.length / 2 }, (_, i) => [flat[2 * i] ?? 0, flat[2 * i + 1] ?? 0])
  return { x, y: Array.from(toFlat(g.data.y), Number) }
}

/** Rows of a flat [n, K] array. */
const rowsOf = (flat: ArrayLike<number>): number[][] =>
  Array.from({ length: flat.length / K }, (_, i) => Array.from({ length: K }, (_, k) => flat[K * i + k] ?? 0))

const argmax = (row: readonly number[]) => row.indexOf(Math.max(...row))

/** The share of each class among labels. */
const shares = (labels: readonly number[]) =>
  Array.from({ length: K }, (_, k) => labels.filter((v) => v === k).length / Math.max(1, labels.length))

/**
 * Train the source classifier, estimate the target shares three ways on one target sample, and sweep the target
 * sample size.
 *
 * @param input - The settings.
 * @param progress - Called with the share of the work done.
 * @returns The estimates, the decision regions, a target subsample and the error sweep.
 */
export function labelShiftStudy(
  input: LabelShiftInput,
  progress: (fraction: number) => void = () => {},
): LabelShiftStudy {
  const { separation, temperature, drift, seed } = input
  const total = input.targetShares.reduce((a, b) => a + Math.max(0, b), 0)
  const truth = input.targetShares.map((v) => (total > 0 ? Math.max(0, v) / total : 1 / K))
  const equal = Array.from({ length: K }, () => 1 / K)
  const sourceMeans = means(separation, 0)
  const targetMeans = means(separation, drift)

  const train = sample(seed, 0, 0, input.sourceSize, equal, sourceMeans)
  const validation = sample(seed, 1, 0, input.sourceSize, equal, sourceMeans)
  const model = multinomial().fit({ x: train.x, y: train.y })
  const logits = (x: number[][]) => Array.from(toFlat(model.decisionFunction(x)), (v) => v / temperature)
  const calibrator = input.recalibrate ? temperatureScaling(rowsOf(logits(validation.x)), validation.y) : null
  const probabilities = (x: number[][]): number[][] =>
    calibrator ? rowsOf(toFlat(calibrator.predict(rowsOf(logits(x))))) : rowsOf(softmaxRows(logits(x), K))
  const validationPredicted = probabilities(validation.x).map(argmax)
  const sourceShares = shares(validation.y)
  const classes = Array.from({ length: K }, (_, k) => k)

  const estimate = (target: { x: number[][]; y: number[] }) => {
    const p = probabilities(target.x)
    const predicted = p.map(argmax)
    const bbse = blackBoxShiftEstimate(validation.y, validationPredicted, predicted, { classes })
    const em = emPriorAdjustment(sourceShares, p, { maxIterations: 300, tol: 1e-7 })
    return {
      estimates: [shares(predicted), [...bbse.targetPriors], [...em.targetPriors]],
      confusion: bbse.confusionMatrix,
      emIterations: em.iterations,
    }
  }

  const target = sample(seed, 2, 0, input.targetSize, truth, targetMeans)
  const shown = estimate(target)
  progress(0.1)

  const sweep = ESTIMATORS.map(() => SWEEP_SIZES.map(() => 0))
  SWEEP_SIZES.forEach((n, j) => {
    for (let r = 1; r <= REPEATS; r++) {
      const e = estimate(sample(seed, 3 + j, r, n, truth, targetMeans))
      e.estimates.forEach((est, i) => {
        const row = sweep[i]
        if (row) row[j] = (row[j] ?? 0) + item(totalVariation(est, truth)) / REPEATS
      })
    }
    progress(0.1 + (0.9 * (j + 1)) / SWEEP_SIZES.length)
  })

  const shownRows = Math.min(300, target.x.length)
  return {
    truth,
    sampleShares: shares(target.y),
    sourceShares,
    estimates: shown.estimates,
    condition: item(cond(shown.confusion)),
    fittedTemperature: calibrator ? temperature / calibrator.params.beta : null,
    emIterations: shown.emIterations,
    gridClass: input.grid.length > 0 ? Array.from(toFlat(model.predict(input.grid)), Number) : [],
    targetX: target.x.slice(0, shownRows),
    targetY: target.y.slice(0, shownRows),
    sweep,
  }
}
