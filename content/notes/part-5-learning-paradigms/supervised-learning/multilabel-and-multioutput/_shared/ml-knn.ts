/**
 * ML-kNN (Zhang and Zhou, 2007) composed from omai-engine's exact neighbour search. It stands in for a missing engine
 * `mlKnn({ k, smoothing })` estimator (sketched in OMAI_ENGINE_GAPS.md). For each label, ML-kNN counts how many of a
 * row's `k` nearest training rows carry the label and turns the count into a posterior with Bayes' rule, using a
 * prior and two count likelihoods estimated on the training rows themselves (each row's neighbours exclude itself).
 */
import { kNearest } from 'omai-engine/numerics/spatial'
import { toArray } from 'omai-engine/tensor'

/** The fitted statistics of ML-kNN for every label. */
export interface MlKnnModel {
  readonly k: number
  readonly smoothing: number
  /** The prior probability of each label, `[labels]`. */
  readonly prior: number[]
  /** `P(count = c | label present)`, `[labels][k + 1]`. */
  readonly present: number[][]
  /** `P(count = c | label absent)`, `[labels][k + 1]`. */
  readonly absent: number[][]
  /** The posterior `P(label present | count = c)`, `[labels][k + 1]`. */
  readonly posterior: number[][]
  readonly x: number[][]
  readonly y: number[][]
}

/** For each query row, the number of its neighbours carrying each label, `[m][labels]`. */
function neighbourCounts(
  x: number[][],
  y: number[][],
  queries: number[][] | undefined,
  k: number,
  excludeSelf: boolean,
): number[][] {
  const labels = y[0]?.length ?? 0
  const idx = toArray(kNearest(x, queries, k, { excludeSelf }).indices) as number[][]
  return idx.map((row) => {
    const c = new Array<number>(labels).fill(0)
    for (const i of row) for (let l = 0; l < labels; l++) c[l] += y[i][l]
    return c
  })
}

/**
 * Fit ML-kNN: label priors and count likelihoods with additive smoothing `smoothing` (1 is Laplace), from leave-one-out
 * neighbour counts on the training rows.
 */
export function fitMlKnn(data: { x: number[][]; y: number[][] }, k: number, smoothing = 1): MlKnnModel {
  const { x, y } = data
  const n = x.length
  const labels = y[0]?.length ?? 0
  const s = smoothing
  const counts = neighbourCounts(x, y, undefined, k, true)
  const prior: number[] = []
  const present: number[][] = []
  const absent: number[][] = []
  const posterior: number[][] = []
  for (let l = 0; l < labels; l++) {
    const positives = y.reduce((a, row) => a + row[l], 0)
    const p1 = (s + positives) / (2 * s + n)
    const c1 = new Array<number>(k + 1).fill(0)
    const c0 = new Array<number>(k + 1).fill(0)
    for (let i = 0; i < n; i++) (y[i][l] === 1 ? c1 : c0)[counts[i][l]]++
    const t1 = c1.reduce((a, b) => a + b, 0)
    const t0 = c0.reduce((a, b) => a + b, 0)
    const e1 = c1.map((c) => (s + c) / (s * (k + 1) + t1))
    const e0 = c0.map((c) => (s + c) / (s * (k + 1) + t0))
    prior.push(p1)
    present.push(e1)
    absent.push(e0)
    posterior.push(e1.map((v, c) => (p1 * v) / (p1 * v + (1 - p1) * e0[c])))
  }
  return { k, smoothing, prior, present, absent, posterior, x, y }
}

/** The ML-kNN posterior of every label for each query row, `[m][labels]`, and the neighbour counts behind it. */
export function mlKnnPosterior(model: MlKnnModel, queries: number[][]): { posterior: number[][]; counts: number[][] } {
  const counts = neighbourCounts(model.x, model.y, queries, model.k, false)
  return { posterior: counts.map((row) => row.map((c, l) => model.posterior[l][c])), counts }
}
