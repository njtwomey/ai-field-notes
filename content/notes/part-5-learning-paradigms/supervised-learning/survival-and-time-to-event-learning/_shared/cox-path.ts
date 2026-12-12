/**
 * The penalised-Cox figure's study: a sparse simulated cohort, and the elastic-net Cox path with its cross-validated
 * partial likelihood (Verweij and van Houwelingen 1993) from omai's `cvCoxPath` (glmnet's coxnet: proximal Newton rounds
 * with coordinate descent, warm-started down a log-spaced grid of penalties).
 */
import { weibull } from 'omai-engine/dists'
import { exponential, Generator, keyFromPath } from 'omai-engine/random'
import { coxData, cvCoxPath } from 'omai-engine/survival'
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

/** The coefficient path on the whole sample and the cross-validated partial likelihood of 30 penalties from λ_max to λ_max / 100. */
export function coxLassoStudy(input: CoxPathInput, progress: (fraction: number) => void = () => {}): CoxPathResult {
  const raw = sparseCohort(input.n, input.p, input.censoringRate, input.seed)
  const x = standardise(raw.x)
  const { time, event } = raw
  // The features are standardised once, on the whole sample, and every fold is fitted on those columns.
  const cv = cvCoxPath(coxData(time, event, x), {
    alpha: input.l1Ratio,
    nLambda: 30,
    ratio: 0.01,
    standardise: false,
    folds: input.folds,
    key: keyFromPath(input.seed, 17),
  })
  progress(1)
  return {
    lambdas: [...cv.lambdas],
    logLambdas: cv.lambdas.map((l) => Math.log10(l)),
    coefs: cv.path.coefs.map((c) => [...c]),
    cvMean: [...cv.mean],
    cvSe: [...cv.se],
    best: cv.best,
    oneSe: cv.oneSe,
    events: event.reduce((a: number, b: number) => a + b, 0),
  }
}
