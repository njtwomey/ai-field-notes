/**
 * Shared simulation for the information-criteria figures: polynomials of degree 0 to MAX_DEGREE fitted by maximum
 * likelihood (Gaussian noise of unknown variance) to samples from a known regression function, the degree each
 * criterion chooses, and the excess error of every fit against the true function. Everything composes engine calls:
 * the fits are `polyfit`, the maximised log-likelihood is `gaussianLogLikelihood`, the criteria are `aic`, `aicc`
 * and `bic`, and the errors are `meanSquaredError` on a fixed grid.
 */
import { aic, aicc, bic, gaussianLogLikelihood } from 'omai-engine/learn/model-selection'
import { meanSquaredError } from 'omai-engine/metrics'
import { polyfit, polyval } from 'omai-engine/numerics/polynomial'
import { Generator, keyFromPath } from 'omai-engine/random'
import { linspace, toFlat } from 'omai-engine/tensor'

export const MAX_DEGREE = 8
export const DEGREES = Array.from({ length: MAX_DEGREE + 1 }, (_, d) => d)
export const N_GRID = [30, 60, 125, 250, 500, 1000, 2000]
export const CRITERIA = ['aic', 'aicc', 'bic'] as const
export type Criterion = (typeof CRITERIA)[number]

/**
 * A regression function on [−1, 1]: `sine` sin(πx), `step` (±0.5, jumping at 0), `quadratic` x² − 0.3, or `wiggly`
 * sin(4x) + 0.5 cos(9x).
 */
export type TargetName = 'sine' | 'step' | 'quadratic' | 'wiggly'
const TARGETS: Record<TargetName, (x: number) => number> = {
  sine: (x) => Math.sin(Math.PI * x),
  step: (x) => (x < 0 ? -0.5 : 0.5),
  quadratic: (x) => x * x - 0.3,
  wiggly: (x) => Math.sin(4 * x) + 0.5 * Math.cos(9 * x),
}

const GRID = Array.from(toFlat(linspace(-1, 1, 201)))
const argmin = (v: ArrayLike<number>) => {
  let best = 0
  for (let i = 1; i < v.length; i++) if (v[i] < v[best]) best = i
  return best
}

/** n training pairs: x uniform on [−1, 1] and y = f(x) + σε with ε ~ N(0, 1). */
function drawTrainingSet(seed: string, target: TargetName, n: number, noise: number) {
  const g = new Generator(keyFromPath(0, seed, 'train'))
  const f = TARGETS[target]
  const x = Array.from(g.uniform([n], -1, 1).data)
  const e = g.normal([n]).data
  return { x, y: x.map((v, i) => f(v) + noise * e[i]) }
}

/** A polynomial of degree d with Gaussian noise of unknown variance, fitted by maximum likelihood. */
export function fitPolynomial(degree: number, x: readonly number[], y: readonly number[]) {
  const coef = polyfit(x, y, degree)
  const predict = (at: readonly number[]): number[] => Array.from(toFlat(polyval(at, coef)))
  const fitted = predict(x)
  const rss = fitted.reduce((a, v, i) => a + (y[i] - v) ** 2, 0)
  return { coef, predict, logLikelihood: gaussianLogLikelihood(rss, x.length) }
}

/** One replicate: the degree each criterion chooses, and the excess error of every degree's fit on the grid. */
export function selectOnce(seed: string, target: TargetName, n: number, noise: number) {
  const train = drawTrainingSet(seed, target, n, noise)
  const truth = GRID.map(TARGETS[target])
  const fits = DEGREES.map((d) => fitPolynomial(d, train.x, train.y))
  // k = degree + 2 parameters: the d + 1 coefficients and the noise variance.
  const criteria: Record<Criterion, number[]> = {
    aic: fits.map((f, d) => aic(f.logLikelihood, d + 2)),
    aicc: fits.map((f, d) => aicc(f.logLikelihood, d + 2, n)),
    bic: fits.map((f, d) => bic(f.logLikelihood, d + 2, n)),
  }
  const excess = fits.map((f) => meanSquaredError(truth, f.predict(GRID)).estimate.value)
  const chosen = Object.fromEntries(CRITERIA.map((c) => [c, argmin(criteria[c])])) as Record<Criterion, number>
  return { chosen, excess, oracle: Math.min(...excess), best: argmin(excess) }
}

export type SelectionSummary = {
  n: number
  /** Fraction of replicates in which each criterion chose each degree. */
  frequency: Record<Criterion, number[]>
  /** Mean excess error of the chosen fit divided by the mean excess error of the best fit on each sample. */
  lossRatio: Record<Criterion, number>
  /** Mean degree each criterion chose. */
  meanDegree: Record<Criterion, number>
  /** Mean degree of the best fit on each sample, the oracle's choice. */
  bestDegree: number
}

/** The selection study over N_GRID: `replicates` samples at each n. */
export function selectionStudy(name: string, target: TargetName, noise: number, replicates: number) {
  return N_GRID.map((n): SelectionSummary => {
    const runs = Array.from({ length: replicates }, (_, r) =>
      selectOnce(`${name}/${target}/${noise}/${n}/${r}`, target, n, noise),
    )
    const oracle = runs.reduce((a, run) => a + run.oracle, 0)
    const frequency = {} as Record<Criterion, number[]>
    const lossRatio = {} as Record<Criterion, number>
    const meanDegree = {} as Record<Criterion, number>
    for (const c of CRITERIA) {
      frequency[c] = DEGREES.map((d) => runs.filter((run) => run.chosen[c] === d).length / replicates)
      lossRatio[c] = runs.reduce((a, run) => a + run.excess[run.chosen[c]], 0) / oracle
      meanDegree[c] = runs.reduce((a, run) => a + run.chosen[c], 0) / replicates
    }
    const bestDegree = runs.reduce((a, run) => a + run.best, 0) / replicates
    return { n, frequency, lossRatio, meanDegree, bestDegree }
  })
}
