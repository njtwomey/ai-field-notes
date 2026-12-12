/**
 * Self-paced learning on noisy labels, composed from engine calls for the curricula-and-data-mixtures note: two Gaussian
 * classes (`gaussianClasses`, with its exact Bayes error), one-sided label noise (`withLabelNoise` with a transition
 * matrix), L2-penalised logistic regression (`linearModel`, binomial family) refitted on the selected rows each round,
 * per-example logistic losses (`binaryCrossEntropyWithLogits`, no reduction) and clean test accuracy
 * (`accuracyScore`).
 *
 * `selfPacedRounds` stands in for a missing engine method (a self-paced wrapper around any estimator with a
 * per-example loss); see OMAI_ENGINE_GAPS.md, section curricula-and-mixtures-1.
 */
import { withLabelNoise } from 'omai-engine/data'
import { gaussianClasses } from 'omai-engine/datasets'
import { linearModel } from 'omai-engine/linear'
import { binaryCrossEntropyWithLogits } from 'omai-engine/losses'
import { accuracyScore } from 'omai-engine/metrics'
import { keyFromPath } from 'omai-engine/random'
import { quantile } from 'omai-engine/stats'
import { type Tensor, toArray, toFlat } from 'omai-engine/tensor'

/** Options of {@link selfPacedStudy}. */
export interface SelfPacedOptions {
  /** Seed of the training draw, the noise and the test draw. */
  readonly seed: number
  /** Number of training rows, split evenly between the classes. */
  readonly n: number
  /** Probability that a class-0 label is flipped to 1 (class-1 labels are kept). */
  readonly noise: number
  /** Fraction of rows the first round selects: λ₁ is this quantile of the losses under the full-data fit. */
  readonly startFraction: number
  /** Factor μ > 1 by which λ grows after each round. */
  readonly growth: number
  /** Number of self-paced rounds after the full-data fit. */
  readonly rounds: number
}

/** A linear decision rule b + w₁x₁ + w₂x₂ > 0. */
export interface Rule {
  readonly intercept: number
  readonly coef: readonly [number, number]
}

/** One round of self-paced learning: the threshold, the rows it selected and the model refitted on them. */
export interface SelfPacedRound {
  /** The loss threshold λ of this round. */
  readonly lambda: number
  /** Whether each training row had loss below λ under the previous model. */
  readonly selected: readonly boolean[]
  /** The logistic regression fitted on the selected rows. */
  readonly rule: Rule
  /** Accuracy of the rule on the clean test set. */
  readonly accuracy: number
  /** Share of the training rows selected. */
  readonly selectedShare: number
  /** Share of the flipped rows that were left out. */
  readonly flippedExcluded: number
}

/** The whole study: data, the full-data fit and every self-paced round. */
export interface SelfPacedStudy {
  readonly x1: readonly number[]
  readonly x2: readonly number[]
  /** Noisy training labels. */
  readonly y: readonly number[]
  /** Whether each training label was flipped. */
  readonly flipped: readonly boolean[]
  /** Logistic regression on every training row (empirical risk minimisation). */
  readonly erm: Rule
  readonly ermAccuracy: number
  /** One minus the exact Bayes error of the clean problem. */
  readonly bayesAccuracy: number
  readonly rounds: readonly SelfPacedRound[]
}

const MEANS = [
  [-1.5, 0],
  [1.5, 0],
]
const L2 = 1

/** L2-penalised logistic regression on rows of x and labels y (omai's alpha is per row, so L2 / n). */
function fitLogistic(x: readonly (readonly number[])[], y: readonly number[]): Rule {
  const model = linearModel({ family: 'binomial', alpha: L2 / Math.max(1, y.length) }).fit({
    x: x as number[][],
    y: y as number[],
  })
  const coef = model.params.coef
  return { intercept: model.params.intercept, coef: [coef[0] ?? 0, coef[1] ?? 0] }
}

/** Logits b + w·x of a rule at each row. */
function logits(rule: Rule, x: readonly (readonly number[])[]): number[] {
  return x.map((r) => rule.intercept + rule.coef[0] * (r[0] ?? 0) + rule.coef[1] * (r[1] ?? 0))
}

/** Per-example logistic losses of a rule. */
function losses(rule: Rule, x: readonly (readonly number[])[], y: readonly number[]): number[] {
  return toFlat(binaryCrossEntropyWithLogits(logits(rule, x), y as number[], { reduction: 'none' }))
}

/** Accuracy of a rule on labelled rows. */
function accuracy(rule: Rule, x: readonly (readonly number[])[], y: readonly number[]): number {
  const predicted = logits(rule, x).map((z) => (z > 0 ? 1 : 0))
  return accuracyScore(y as number[], predicted).estimate.value
}

/**
 * Self-paced learning (Kumar, Packer and Koller, 2010) with hard weights: start from a model, then each round select the
 * rows whose loss is below λ, refit on them, and multiply λ by the growth factor. Stands in for a missing engine
 * method.
 *
 * @param fit - Fits a model to selected rows.
 * @param loss - Per-example losses of a model on all rows.
 * @param start - The model the first selection uses.
 * @param lambda0 - The first threshold.
 * @param growth - The factor μ applied to λ after each round.
 * @param rounds - The number of rounds.
 * @returns For each round, λ, the selection and the refitted model.
 */
export function selfPacedRounds<M>(
  fit: (rows: readonly number[]) => M,
  loss: (model: M) => readonly number[],
  start: M,
  lambda0: number,
  growth: number,
  rounds: number,
): { lambda: number; selected: boolean[]; model: M }[] {
  const out: { lambda: number; selected: boolean[]; model: M }[] = []
  let model = start
  let lambda = lambda0
  for (let t = 0; t < rounds; t++) {
    const selected = loss(model).map((l) => l < lambda)
    const rows = selected.flatMap((s, i) => (s ? [i] : []))
    // An empty selection keeps the previous model.
    if (rows.length > 0) model = fit(rows)
    out.push({ lambda, selected, model })
    lambda *= growth
  }
  return out
}

/** Run the full study: draw the data, fit the full-data baseline, then run the self-paced rounds. */
export function selfPacedStudy(options: SelfPacedOptions): SelfPacedStudy {
  const clean = gaussianClasses(keyFromPath(options.seed, 1), { means: MEANS, n: options.n })
  const noisy = withLabelNoise(clean, {
    transition: [
      [1 - options.noise, options.noise],
      [0, 1],
    ],
    key: keyFromPath(options.seed, 2),
  })
  const x = toArray(noisy.data.x) as number[][]
  const y = Array.from(toFlat(noisy.data.y))
  const flippedTensor = noisy.truth.latents?.['flipped']
  const flipped =
    flippedTensor === undefined ? y.map(() => false) : Array.from(toFlat(flippedTensor as Tensor), Boolean)
  const test = gaussianClasses(keyFromPath(options.seed, 3), { means: MEANS, n: 2000 })
  const xTest = toArray(test.data.x) as number[][]
  const yTest = Array.from(toFlat(test.data.y))

  const erm = fitLogistic(x, y)
  const startLosses = losses(erm, x, y)
  const lambda0 = quantile(startLosses, options.startFraction)
  const nFlipped = flipped.filter(Boolean).length
  const rounds = selfPacedRounds(
    (rows) =>
      fitLogistic(
        rows.map((i) => x[i] ?? []),
        rows.map((i) => y[i] ?? 0),
      ),
    (rule) => losses(rule, x, y),
    erm,
    lambda0,
    options.growth,
    options.rounds,
  ).map((r): SelfPacedRound => ({
    lambda: r.lambda,
    selected: r.selected,
    rule: r.model,
    accuracy: accuracy(r.model, xTest, yTest),
    selectedShare: r.selected.filter(Boolean).length / Math.max(1, y.length),
    flippedExcluded: nFlipped === 0 ? 0 : flipped.filter((f, i) => f && !r.selected[i]).length / nFlipped,
  }))
  return {
    x1: x.map((r) => r[0] ?? 0),
    x2: x.map((r) => r[1] ?? 0),
    y,
    flipped,
    erm,
    ermAccuracy: accuracy(erm, xTest, yTest),
    bayesAccuracy: 1 - (clean.truth.bayesError ?? 0),
    rounds,
  }
}

/** The two ends of a rule's boundary line across [lo, hi] in x₂ (vertical sweep, since the boundary is near x₁ = c). */
export function boundaryLine(rule: Rule, lo: number, hi: number): { x: number[]; y: number[] } {
  const [w1, w2] = rule.coef
  if (Math.abs(w1) < 1e-12) return { x: [], y: [] }
  const at = (x2: number) => -(rule.intercept + w2 * x2) / w1
  return { x: [at(lo), at(hi)], y: [lo, hi] }
}
