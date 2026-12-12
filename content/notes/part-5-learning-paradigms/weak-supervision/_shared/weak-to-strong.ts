/**
 * The weak-to-strong study of the weak-to-strong-generalisation note, composed from omai-engine calls. Two moons
 * (`moons`) stand in for a task; a logistic regression on the raw inputs (`linearModel`), fitted to a few true labels,
 * is the weak supervisor; a Laplacian eigenmap of all the inputs (`spectralEmbedding`), learnt without labels, stands in
 * for the strong model's pretraining, and a logistic regression on its first k coordinates is the strong student's
 * fine-tuned head. The student is fitted to the supervisor's labels naively and with the auxiliary confidence loss
 * (`confidenceFit`, a stand-in for a missing engine loss), and to the true labels for the strong ceiling.
 */
import { generate } from 'omai-engine/data'
import { moons } from 'omai-engine/datasets'
import type { Estimator } from 'omai-engine/learn'
import { linearModel } from 'omai-engine/linear'
import { spectralEmbedding } from 'omai-engine/manifold'
import { accuracyScore } from 'omai-engine/metrics'
import { keyFromPath } from 'omai-engine/random'
import { toArray, toFlat } from 'omai-engine/tensor'

/** Pool of inputs (half transfer set, half test set), the moons' noise, the eigenmap's neighbours and dimensions. */
const POOL = 600
const NOISE = 0.12
const NEIGHBOURS = 8
export const MAX_K = 10
/** Alternations of the confidence fit after the naive fit. */
const ROUNDS = 10

export interface WeakToStrongInput {
  /** True labels the weak supervisor is fitted to. */
  readonly weakLabels: number
  /** Weight α of the student's own hardened predictions in the confidence loss. */
  readonly alpha: number
  readonly seed: number
}

/** Test accuracies for a student that sees the first k eigenmap coordinates. */
export interface StudentRow {
  readonly k: number
  /** Head fitted to the true labels of the transfer set. */
  readonly ceiling: number
  /** Head fitted to the supervisor's labels. */
  readonly naive: number
  /** Head fitted with the auxiliary confidence loss. */
  readonly confident: number
  /** Share of test points on which each student agrees with the supervisor. */
  readonly naiveAgreement: number
  readonly confidentAgreement: number
  /** Predicted class of each test point. */
  readonly naivePredictions: number[]
  readonly confidentPredictions: number[]
}

export interface WeakToStrongResult {
  readonly tag: string
  /** Test points and their true classes. */
  readonly x1: number[]
  readonly x2: number[]
  readonly truth: number[]
  /** The supervisor: its test accuracy, its accuracy on the transfer labels it gives, and its boundary w·x + b = 0. */
  readonly weak: {
    readonly accuracy: number
    readonly labelAccuracy: number
    readonly w: [number, number]
    readonly b: number
  }
  readonly rows: StudentRow[]
}

const head = (): Estimator => linearModel({ family: 'binomial', alpha: 1e-3 })

/** Class 1 where the decision function is positive. */
const classesOf = (fitted: ReturnType<Estimator['fit']>, x: number[][]): number[] =>
  fitted.decisionFunction ? Array.from(toFlat(fitted.decisionFunction(x)), (v) => (v > 0 ? 1 : 0)) : x.map(() => 0)

const accuracy = (truth: number[], predicted: number[]) => accuracyScore(truth, predicted).estimate.value

/**
 * The auxiliary confidence loss of Burns et al. (2023), L = (1 − α) CE(f, f_w) + α CE(f, f̂_t), fitted to a binary
 * classifier that accepts sample weights. f̂_t hardens the student's own probabilities at the threshold t that gives
 * them the weak labels' share of class 1. Each round fixes f̂_t and refits; the cross-entropy against the mixed target is
 * the weighted fit to two copies of the rows, one labelled by the supervisor (weight 1 − α) and one by f̂_t (weight α).
 * Round 0 is the naive fit (α = 0), as the paper warms α up from 0.
 *
 * Stands in for a missing engine loss (OMAI_ENGINE_GAPS.md, weak-supervision-1: `confidenceLoss`).
 */
export function confidenceFit(
  estimator: Estimator,
  x: number[][],
  weak: number[],
  alpha: number,
  rounds = ROUNDS,
): ReturnType<Estimator['fit']> {
  let fitted = estimator.fit({ x, y: weak })
  if (alpha <= 0) return fitted
  const share = weak.reduce((s, v) => s + v, 0) / weak.length
  const doubled = x.concat(x)
  for (let r = 0; r < rounds; r++) {
    const proba = fitted.predictProba ? toFlat(fitted.predictProba(x)) : []
    const p = x.map((_, i) => proba[2 * i + 1] ?? 0)
    const sorted = [...p].sort((u, v) => u - v)
    const t = sorted[Math.min(sorted.length - 1, Math.floor((1 - share) * sorted.length))] ?? 0.5
    const hardened = p.map((v) => (v >= t ? 1 : 0))
    fitted = estimator.fit({
      x: doubled,
      y: weak.concat(hardened),
      weights: weak.map(() => 1 - alpha).concat(hardened.map(() => alpha)),
    })
  }
  return fitted
}

/** The supervisor, the eigenmap and the students for every k from 1 to MAX_K, on one draw. */
export function weakToStrong(input: WeakToStrongInput, tag = ''): WeakToStrongResult {
  const { weakLabels, alpha, seed } = input
  const draw = (n: number, part: number) => {
    const d = generate(moons, { knobs: { n, noise: NOISE, spacing: 'random' }, key: keyFromPath(seed, part) }).data
    return { x: toArray(d.x) as number[][], y: Array.from(toFlat(d.y)) }
  }
  const pool = draw(POOL, 1)
  const supervised = draw(weakLabels, 2)
  // Even rows form the transfer set the supervisor labels; odd rows are the test set.
  const transfer = pool.x.flatMap((_, i) => (i % 2 === 0 ? [i] : []))
  const tested = pool.x.flatMap((_, i) => (i % 2 === 1 ? [i] : []))
  const truthT = transfer.map((i) => pool.y[i])
  const truthE = tested.map((i) => pool.y[i])

  const weakFit = head().fit(supervised)
  const weakAll = classesOf(weakFit, pool.x)
  const weakT = transfer.map((i) => weakAll[i])
  const weakE = tested.map((i) => weakAll[i])
  const params = weakFit.params as unknown as { coef?: number[]; intercept?: number }
  const w: [number, number] = [params.coef?.[0] ?? 0, params.coef?.[1] ?? 0]

  // The eigenmap is learnt from every input, with no labels; coordinates scaled to unit mean square.
  const embedding = spectralEmbedding({ nComponents: MAX_K, nNeighbors: NEIGHBOURS }).fit({ x: pool.x }).params
    .embedding as number[][]
  const scale = Math.sqrt(POOL)

  const rows: StudentRow[] = []
  for (let k = 1; k <= MAX_K; k++) {
    const features = embedding.map((r) => r.slice(0, k).map((v) => v * scale))
    const fT = transfer.map((i) => features[i])
    const fE = tested.map((i) => features[i])
    const ceilingP = classesOf(head().fit({ x: fT, y: truthT }), fE)
    const naiveP = classesOf(head().fit({ x: fT, y: weakT }), fE)
    const confidentP = classesOf(confidenceFit(head(), fT, weakT, alpha), fE)
    rows.push({
      k,
      ceiling: accuracy(truthE, ceilingP),
      naive: accuracy(truthE, naiveP),
      confident: accuracy(truthE, confidentP),
      naiveAgreement: accuracy(weakE, naiveP),
      confidentAgreement: accuracy(weakE, confidentP),
      naivePredictions: naiveP,
      confidentPredictions: confidentP,
    })
  }
  return {
    tag,
    x1: tested.map((i) => pool.x[i][0]),
    x2: tested.map((i) => pool.x[i][1]),
    truth: truthE,
    weak: { accuracy: accuracy(truthE, weakE), labelAccuracy: accuracy(truthT, weakT), w, b: params.intercept ?? 0 },
    rows,
  }
}

/** Performance gap recovered: (student − weak) / (ceiling − weak). */
export const gapRecovered = (student: number, weak: number, ceiling: number): number =>
  ceiling > weak ? (student - weak) / (ceiling - weak) : Number.NaN
