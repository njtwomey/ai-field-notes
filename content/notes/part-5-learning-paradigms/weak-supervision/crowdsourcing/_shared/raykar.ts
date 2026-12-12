/**
 * The learning-from-crowds study: binary crowds from omai-engine's `crowdLabels`, given two Gaussian features per item,
 * and four logistic regressions (`linearModel`, binomial family) trained on what the crowd says: the majority vote, the
 * Dawid–Skene posterior (`dawidSkene`, full mode, the two-coin model), the joint EM of Raykar et al. (`crowdClassifier`,
 * a stand-in), and the true labels as a ceiling.
 */
import { dawidSkene, type Estimator, majorityVote } from 'omai-engine/learn'
import { linearModel } from 'omai-engine/linear'
import { Generator, keyFromPath } from 'omai-engine/random'
import { toFlat } from 'omai-engine/tensor'
import { accuracy, drawCrowd } from './crowd'

/** A linear boundary w·x + b = 0 of a logistic regression. */
export interface Boundary {
  readonly w: [number, number]
  readonly b: number
}

const head = (): Estimator => linearModel({ family: 'binomial', alpha: 1e-3 })

/** Logistic regression on soft targets: every row twice, labelled 1 with weight μ and 0 with weight 1 − μ. */
function softFit(x: number[][], mu: readonly number[]) {
  const eps = 1e-9
  return head().fit({
    x: x.concat(x),
    y: x.map(() => 1).concat(x.map(() => 0)),
    weights: mu.map((v) => Math.max(eps, v)).concat(mu.map((v) => Math.max(eps, 1 - v))),
  })
}

function boundaryOf(fitted: ReturnType<Estimator['fit']>): Boundary {
  const p = fitted.params as unknown as { coef?: number[]; intercept?: number }
  return { w: [p.coef?.[0] ?? 0, p.coef?.[1] ?? 0], b: p.intercept ?? 0 }
}

const sigmoid = (z: number) => 1 / (1 + Math.exp(-z))
const logit = (p: number) => Math.log(p / (1 - p))

/** A fitted model of Raykar et al.: the classifier and every annotator's sensitivity and specificity. */
export interface CrowdClassifierFit {
  readonly boundary: Boundary
  /** Posterior probability that each training item is positive. */
  readonly mu: number[]
  /** α_j = P(annotator j says 1 | true 1). */
  readonly sensitivity: number[]
  /** β_j = P(annotator j says 0 | true 0). */
  readonly specificity: number[]
  readonly iterations: number
}

/**
 * Learning from crowds (Raykar et al. 2010), binary, by EM. The classifier is logistic regression,
 * p_i = σ(w·x_i + b); annotator j is a two-coin model with sensitivity α_j and specificity β_j. Starts from the
 * majority-vote shares of the engine's `majorityVote`. M-step: α_j and β_j are the soft proportions (with a
 * pseudo-count `smoothing` on each count, a MAP estimate under Beta priors), and the classifier is refitted to the soft
 * targets μ_i. E-step: logit μ_i = logit p_i + Σ_j [y_ij log(α_j / (1 − β_j)) + (1 − y_ij) log((1 − α_j) / β_j)].
 *
 * Stands in for a missing engine estimator (OMAI_ENGINE_GAPS.md, crowdsourcing-1: `crowdClassifier`).
 */
export function crowdClassifier(
  x: number[][],
  votes: number[][],
  options: { readonly maxIter?: number; readonly smoothing?: number; readonly tol?: number } = {},
): CrowdClassifierFit {
  const maxIter = options.maxIter ?? 30
  const s = options.smoothing ?? 1
  const tol = options.tol ?? 1e-6
  const m = votes[0]?.length ?? 0
  let mu = majorityVote(votes, { classes: [0, 1] }).proba.map((r) => r[1])
  let fitted = softFit(x, mu)
  let sensitivity = new Array<number>(m).fill(0.5)
  let specificity = new Array<number>(m).fill(0.5)
  let iterations = 0
  for (let it = 0; it < maxIter; it++) {
    // M-step: the annotators' soft proportions and the classifier on soft targets.
    const pos = new Array<number>(m).fill(0)
    const posSaid1 = new Array<number>(m).fill(0)
    const neg = new Array<number>(m).fill(0)
    const negSaid0 = new Array<number>(m).fill(0)
    votes.forEach((row, i) =>
      row.forEach((v, j) => {
        if (v < 0) return
        pos[j] += mu[i]
        neg[j] += 1 - mu[i]
        if (v === 1) posSaid1[j] += mu[i]
        else negSaid0[j] += 1 - mu[i]
      }),
    )
    sensitivity = pos.map((p, j) => (posSaid1[j] + s) / (p + 2 * s))
    specificity = neg.map((q, j) => (negSaid0[j] + s) / (q + 2 * s))
    fitted = softFit(x, mu)
    // E-step: the classifier's log-odds plus each annotator's log-likelihood ratio.
    const proba = fitted.predictProba ? toFlat(fitted.predictProba(x)) : []
    const next = votes.map((row, i) => {
      const p = Math.min(1 - 1e-12, Math.max(1e-12, proba[2 * i + 1] ?? 0.5))
      let z = logit(p)
      row.forEach((v, j) => {
        if (v < 0) return
        const a = sensitivity[j]
        const b = specificity[j]
        z += v === 1 ? Math.log(a / (1 - b)) : Math.log((1 - a) / b)
      })
      return sigmoid(z)
    })
    const change = Math.max(...next.map((v, i) => Math.abs(v - mu[i])))
    mu = next
    iterations = it + 1
    if (change < tol) break
  }
  return { boundary: boundaryOf(fitted), mu, sensitivity, specificity, iterations }
}

export interface CrowdLearningInput {
  /** Workers who label each item. */
  readonly perItem: number
  readonly spammers: number
  readonly adversaries: number
  readonly seed: number
}

/** The four pipelines' boundaries and scores. */
export type Pipeline = 'majority' | 'twoStage' | 'joint' | 'gold'

export interface CrowdLearningResult {
  /** Training items: features and true classes. */
  readonly x1: number[]
  readonly x2: number[]
  readonly truth: number[]
  readonly boundary: Record<Pipeline, Boundary>
  /** Accuracy of each classifier on fresh test items. */
  readonly test: Record<Pipeline, number>
  /** Accuracy of the training labels each pipeline infers (majority vote, Dawid–Skene, the joint posterior). */
  readonly labels: Record<'majority' | 'twoStage' | 'joint', number>
  /** True and joint-EM estimates of each annotator's balanced accuracy (α + β) / 2, and each annotator's kind. */
  readonly annotators: { readonly truth: number[]; readonly joint: number[]; readonly kinds: string[] }
}

/** Training items, annotators, test items, class means ±MEAN and the honest workers' skill. */
export const TRAIN = 200
export const WORKERS = 10
const TEST = 2000
export const MEAN: [number, number] = [1, 0.6]
const SKILL = 3

/** Draws the items' features: x = ±MEAN + standard normal noise, + for class 1. */
function features(truth: readonly number[], g: Generator): number[][] {
  const z = toFlat(g.normal([truth.length, 2]))
  return truth.map((y, i) => [(2 * y - 1) * MEAN[0] + z[2 * i], (2 * y - 1) * MEAN[1] + z[2 * i + 1]])
}

/** The part of the line w·x + b = 0 inside the square [−half, half]², as two end points (empty when w = 0). */
export function boundarySegment(bd: Boundary, half: number): { x: number[]; y: number[] } {
  const [w0, w1] = bd.w
  if (Math.abs(w0) < 1e-12 && Math.abs(w1) < 1e-12) return { x: [], y: [] }
  if (Math.abs(w1) >= Math.abs(w0)) return { x: [-half, half], y: [-half, half].map((u) => -(w0 * u + bd.b) / w1) }
  return { x: [-half, half].map((u) => -(w1 * u + bd.b) / w0), y: [-half, half] }
}

const classify = (bd: Boundary, x: readonly number[][]) =>
  x.map((r) => (bd.w[0] * r[0] + bd.w[1] * r[1] + bd.b > 0 ? 1 : 0))

/** One crowd, the four pipelines and their scores. */
export function crowdLearning(input: CrowdLearningInput): CrowdLearningResult {
  const { perItem, spammers, adversaries, seed } = input
  const crowd = drawCrowd(
    { items: TRAIN, workers: WORKERS, perItem, classes: 2, skill: SKILL, spammers, adversaries },
    seed,
  )
  const { votes, truth } = crowd
  const x = features(truth, new Generator(keyFromPath(seed, 1)))
  const gTest = new Generator(keyFromPath(seed, 2))
  const testTruth = toFlat(gTest.uniform([TEST])).map((u) => (u < 0.5 ? 1 : 0))
  const xTest = features(testTruth, gTest)

  const mv = majorityVote(votes, { classes: [0, 1], ties: 'random', key: keyFromPath(seed, 3) }).labels
  const mvLabels = mv.map((v) => (v < 0 ? 0 : v))
  const ds = dawidSkene({ mode: 'full', classes: [0, 1], smoothing: 1, maxIter: 50, tol: 1e-8 }).fit({ x: votes })
  const joint = crowdClassifier(x, votes)

  const boundary: Record<Pipeline, Boundary> = {
    majority: boundaryOf(head().fit({ x, y: mvLabels })),
    twoStage: boundaryOf(
      softFit(
        x,
        ds.posterior.map((p) => p[1]),
      ),
    ),
    joint: joint.boundary,
    gold: boundaryOf(head().fit({ x, y: truth })),
  }
  const test = {} as Record<Pipeline, number>
  for (const k of Object.keys(boundary) as Pipeline[]) test[k] = accuracy(testTruth, classify(boundary[k], xTest))
  return {
    x1: x.map((r) => r[0]),
    x2: x.map((r) => r[1]),
    truth,
    boundary,
    test,
    labels: {
      majority: accuracy(truth, mvLabels),
      twoStage: accuracy(truth, [...ds.labels]),
      joint: accuracy(
        truth,
        joint.mu.map((v) => (v > 0.5 ? 1 : 0)),
      ),
    },
    annotators: {
      truth: crowd.confusion.map((c) => (c[0][0] + c[1][1]) / 2),
      joint: joint.sensitivity.map((a, j) => (a + joint.specificity[j]) / 2),
      kinds: crowd.kinds,
    },
  }
}
