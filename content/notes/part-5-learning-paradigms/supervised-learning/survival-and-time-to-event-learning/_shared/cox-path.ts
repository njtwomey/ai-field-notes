/**
 * Elastic-net Cox regression along a path of penalties (Simon et al. 2011, glmnet's coxnet) composed from omai-engine
 * calls: at each penalty, Newton's quadratic approximation of the partial log-likelihood in the risk scores gives
 * working weights and responses, and omai's `linearModel` (weighted least squares with an elastic-net penalty,
 * coordinate descent) solves the penalised quadratic; three to six such rounds converge. Cross-validation scores each
 * penalty by the cross-validated partial likelihood of Verweij and van Houwelingen (1993), with the engine's
 * `coxProblem(...).logLikelihood`.
 *
 * Stands in for a missing engine function, `coxPath` with `cvCoxPath` in omai-engine/survival (OMAI_ENGINE_GAPS.md,
 * survival-and-time-to-event-learning-1).
 */
import { weibull } from 'omai-engine/dists'
import { kFold, splitIndices } from 'omai-engine/learn/model-selection'
import { linearModel } from 'omai-engine/linear'
import { exponential, Generator, keyFromPath } from 'omai-engine/random'
import { coxData, coxProblem } from 'omai-engine/survival'
import { toFlat } from 'omai-engine/tensor'

/** The true coefficients of the sparse cohort: five active features, the rest zero. */
export const ACTIVE = [1.0, -0.8, 0.6, -0.5, 0.4]

/** A cohort with p standard normal features, the first five active, exponential event times with baseline rate 0.2. */
export function sparseCohort(n: number, p: number, censoringRate: number, seed: number) {
  const g = new Generator(keyFromPath(seed, 13, n, p))
  const z = toFlat(g.normal([n, p]))
  const x = Array.from({ length: n }, (_, i) => Array.from({ length: p }, (_, j) => z[i * p + j] ?? 0))
  const eta = x.map((row) => ACTIVE.reduce((a, b, j) => a + b * (row[j] ?? 0), 0))
  // Exponential = Weibull with shape 1; rate 0.2 e^eta, so the scale is 5 e^-eta.
  const latent = toFlat(
    weibull(
      1,
      eta.map((e) => 5 * Math.exp(-e)),
    ).sample(g.nextKey()),
  )
  const censor = toFlat(exponential(g.nextKey(), [n], censoringRate))
  const time: number[] = Array.from(latent, (t, i) => Math.min(t, censor[i] ?? Infinity))
  const event: number[] = Array.from(latent, (t, i) => (t <= (censor[i] ?? Infinity) ? 1 : 0))
  return { x, time, event }
}

/**
 * The gradient and the diagonal of minus the Hessian of the partial log-likelihood with respect to the risk scores
 * (Breslow ties): g_k = d_k - e^eta_k A_k and w_k = e^eta_k A_k - e^(2 eta_k) B_k, with A_k and B_k the sums of
 * d_i / S_i and d_i / S_i^2 over event times t_i <= t_k, S_i the total e^eta of the risk set at t_i.
 */
export function coxWorkingWeights(eta: readonly number[], time: readonly number[], event: readonly number[]) {
  const n = eta.length
  const order = eta.map((_, i) => i).sort((a, b) => (time[a] ?? 0) - (time[b] ?? 0))
  const e = order.map((i) => Math.exp(eta[i] ?? 0))
  const tail = new Float64Array(n + 1)
  for (let k = n - 1; k >= 0; k--) tail[k] = (tail[k + 1] ?? 0) + (e[k] ?? 0)
  const gradient = new Array<number>(n).fill(0)
  const weight = new Array<number>(n).fill(0)
  let a = 0
  let b = 0
  let k = 0
  while (k < n) {
    const t = time[order[k] ?? 0] ?? 0
    let j = k
    let d = 0
    while (j < n && time[order[j] ?? 0] === t) d += event[order[j++] ?? 0] ?? 0
    const s = tail[k] ?? 1
    a += d / s
    b += d / (s * s)
    for (let m = k; m < j; m++) {
      const i = order[m] ?? 0
      const ei = e[m] ?? 0
      gradient[i] = (event[i] ?? 0) - ei * a
      weight[i] = ei * a - ei * ei * b
    }
    k = j
  }
  return { gradient, weight }
}

/** Fit the elastic-net Cox model at one penalty by IRLS rounds, each a weighted elastic net solved by omai. */
export function fitPenalisedCox(
  x: readonly (readonly number[])[],
  time: readonly number[],
  event: readonly number[],
  lambda: number,
  l1Ratio: number,
  start: readonly number[],
  rounds = 6,
): number[] {
  const n = x.length
  let beta = [...start]
  for (let r = 0; r < rounds; r++) {
    const eta = x.map((row) => row.reduce((acc, v, j) => acc + v * (beta[j] ?? 0), 0))
    const { gradient, weight } = coxWorkingWeights(eta, time, event)
    const w = weight.map((v) => Math.max(v, 1e-8))
    const z = eta.map((v, i) => v + (gradient[i] ?? 0) / (w[i] ?? 1))
    const sw = w.reduce((s, v) => s + v, 0)
    // omai scales the squared error by 1 / (2 sum w); the Newton approximation of -l/n is scaled by 1 / (2 n).
    const model = linearModel({
      family: 'gaussian',
      alpha: (lambda * n) / sw,
      l1Ratio,
      fitIntercept: false,
      solver: 'coordinate-descent',
      maxIter: 2000,
      tol: 1e-7,
    }).fit({ x: x.map((row) => [...row]), y: z, weights: w })
    const next = [...model.params.coef]
    const change = Math.max(...next.map((v, j) => Math.abs(v - (beta[j] ?? 0))))
    beta = next
    if (change < 1e-6) break
  }
  return beta
}

/** Columns scaled to mean 0 and standard deviation 1, as coxnet does before fitting. */
export function standardise(x: readonly (readonly number[])[]): number[][] {
  const n = x.length
  const p = x[0]?.length ?? 0
  const mean = Array.from({ length: p }, (_, j) => x.reduce((a, r) => a + (r[j] ?? 0), 0) / n)
  const sd = Array.from({ length: p }, (_, j) =>
    Math.sqrt(x.reduce((a, r) => a + ((r[j] ?? 0) - (mean[j] ?? 0)) ** 2, 0) / n),
  )
  return x.map((r) => r.map((v, j) => (v - (mean[j] ?? 0)) / ((sd[j] ?? 1) || 1)))
}

/** The largest useful penalty: the smallest lambda at which every coefficient is zero. */
export function lambdaMax(
  x: readonly (readonly number[])[],
  time: readonly number[],
  event: readonly number[],
  l1Ratio: number,
) {
  const n = x.length
  const { gradient } = coxWorkingWeights(new Array<number>(n).fill(0), time, event)
  const p = x[0]?.length ?? 0
  let m = 0
  for (let j = 0; j < p; j++)
    m = Math.max(m, Math.abs(x.reduce((a, r, i) => a + (r[j] ?? 0) * (gradient[i] ?? 0), 0)) / n)
  return m / Math.max(l1Ratio, 1e-3)
}

/** The path: coefficients at each penalty of a log-spaced grid from lambdaMax down to ratio * lambdaMax, warm-started. */
export function coxPath(
  x: readonly (readonly number[])[],
  time: readonly number[],
  event: readonly number[],
  lambdas: readonly number[],
  l1Ratio: number,
): number[][] {
  const p = x[0]?.length ?? 0
  let start = new Array<number>(p).fill(0)
  return lambdas.map((lambda) => {
    start = fitPenalisedCox(x, time, event, lambda, l1Ratio, start)
    return start
  })
}

/** Input of {@link coxLassoStudy}. */
export interface CoxPathInput {
  readonly n: number
  readonly p: number
  readonly l1Ratio: number
  readonly censoringRate: number
  readonly folds: number
  readonly seed: number
}

/** Result of {@link coxLassoStudy}. */
export interface CoxPathResult {
  readonly lambdas: number[]
  readonly logLambdas: number[]
  /** coefs[k][j]: coefficient j at penalty k (on standardised features). */
  readonly coefs: number[][]
  /** Cross-validated partial log-likelihood per event at each penalty (higher is better), with its standard error. */
  readonly cvMean: number[]
  readonly cvSe: number[]
  readonly best: number
  readonly oneSe: number
  readonly events: number
}

/** The coefficient path on the whole sample and the cross-validated partial likelihood of every penalty. */
export function coxLassoStudy(input: CoxPathInput, progress: (fraction: number) => void = () => {}): CoxPathResult {
  const raw = sparseCohort(input.n, input.p, input.censoringRate, input.seed)
  const x = standardise(raw.x)
  const { time, event } = raw
  const top = lambdaMax(x, time, event, input.l1Ratio)
  const K = 30
  const lambdas = Array.from({ length: K }, (_, k) => top * Math.pow(0.01, k / (K - 1)))
  const coefs = coxPath(x, time, event, lambdas, input.l1Ratio)
  progress(1 / (input.folds + 1))
  const full = coxProblem(coxData(time, event, x), { ties: 'breslow' })
  const splits = splitIndices(kFold(input.folds, { shuffle: true }), { n: input.n }, keyFromPath(input.seed, 17))
  // cv[f][k]: the fold's contribution l(beta_-f) - l_-f(beta_-f), per event in the fold.
  const cv = splits.map((split, f) => {
    const train = Array.from(split.train)
    const test = Array.from(split.test)
    const xt = train.map((i) => x[i] ?? [])
    const tt = train.map((i) => time[i] ?? 0)
    const et = train.map((i) => event[i] ?? 0)
    const part = coxProblem(coxData(tt, et, xt), { ties: 'breslow' })
    const path = coxPath(xt, tt, et, lambdas, input.l1Ratio)
    const eventsOut = Math.max(
      1,
      test.reduce((a, i) => a + (event[i] ?? 0), 0),
    )
    progress((f + 2) / (input.folds + 1))
    return path.map((b) => (full.logLikelihood(b) - part.logLikelihood(b)) / eventsOut)
  })
  const cvMean = lambdas.map((_, k) => cv.reduce((a, row) => a + (row[k] ?? 0), 0) / cv.length)
  const cvSe = lambdas.map((_, k) => {
    const m = cvMean[k] ?? 0
    const v = cv.reduce((a, row) => a + ((row[k] ?? 0) - m) ** 2, 0) / Math.max(1, cv.length - 1)
    return Math.sqrt(v / cv.length)
  })
  let bestK = 0
  cvMean.forEach((m, k) => {
    if (m > (cvMean[bestK] ?? -Infinity)) bestK = k
  })
  const floor = (cvMean[bestK] ?? 0) - (cvSe[bestK] ?? 0)
  const oneSeK = cvMean.findIndex((m) => m >= floor)
  return {
    lambdas,
    logLambdas: lambdas.map((l) => Math.log10(l)),
    coefs,
    cvMean,
    cvSe,
    best: lambdas[bestK] ?? 0,
    oneSe: lambdas[Math.max(0, oneSeK)] ?? 0,
    events: event.reduce((a: number, b: number) => a + b, 0),
  }
}
