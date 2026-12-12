/**
 * The bias–variance study behind `BiasVarianceSpecimen`, composed from omai-engine: training sets of n points with x
 * uniform on [−1, 1] and y = f(x) + σε, a least-squares polynomial (batched `lstsq` on `polyvander` designs, ridge by
 * the augmented system) or `kNeighboursRegressor` fitted to each, and `biasVariance` on the fits at a grid of x.
 */
import { biasVariance, kNeighboursRegressor } from 'omai-engine/learn'
import { lstsq } from 'omai-engine/numerics/linalg'
import { polyvander } from 'omai-engine/numerics/polynomial'
import { Generator, keyFromPath } from 'omai-engine/random'
import { broadcastTo, concat, eye, linspace, matmul, mul, reshape, toFlat, zeros } from 'omai-engine/tensor'

/** The regression functions on [−1, 1]. */
export type Target = 'sine' | 'step' | 'quadratic' | 'wiggly'
export const TARGET_FUNCTIONS: Record<Target, (x: number) => number> = {
  sine: (x) => Math.sin(Math.PI * x),
  step: (x) => (x < 0 ? -0.5 : 0.5),
  quadratic: (x) => x * x - 0.3,
  wiggly: (x) => Math.sin(4 * x) + 0.5 * Math.cos(9 * x),
}

/** The evaluation grid: 101 points on [−1, 1]. */
export const GRID = Array.from(toFlat(linspace(-1, 1, 101)))
const GRID_ROWS = GRID.map((v) => [v])

/** R training sets of n points, row r of each array being set r (the same rows whatever R is). */
export interface TrainingSets {
  readonly repeats: number
  readonly n: number
  readonly x: Float64Array
  readonly y: Float64Array
}

/** The model fitted to every set: a polynomial of a degree (ridge λ ≥ 0), or k-nearest-neighbour regression. */
export type Model =
  | { readonly kind: 'polynomial'; readonly degree: number; readonly ridge: number }
  | { readonly kind: 'knn'; readonly k: number }

/** The totals of one decomposition, averaged over the grid. */
export interface Totals {
  readonly bias2: number
  readonly variance: number
  readonly noise: number
  readonly error: number
  /** The mean squared error of each fit on its own training set, averaged over the sets. */
  readonly trainError: number
}

/**
 * Draw the training sets: x and ε come from their own key paths, so the first rows are the same whatever the number
 * of sets.
 */
export function trainingSets(target: Target, noise: number, n: number, repeats: number, seed: number): TrainingSets {
  const f = TARGET_FUNCTIONS[target]
  const x = toFlat(new Generator(keyFromPath(0, 'bias-variance', seed, 'x')).uniform([repeats, n], -1, 1))
  const e = toFlat(new Generator(keyFromPath(0, 'bias-variance', seed, 'noise')).normal([repeats, n]))
  const y = x.map((v, i) => f(v) + noise * e[i])
  return { repeats, n, x: Float64Array.from(x), y: Float64Array.from(y) }
}

/** Every set's fit on the grid, [R × 101], and on its own points, [R × n]. */
export function fitAll(sets: TrainingSets, model: Model): { grid: Float64Array; own: Float64Array } {
  const { repeats: r, n } = sets
  if (model.kind === 'polynomial') {
    const p = model.degree + 1
    const design = reshape(polyvander(sets.x, model.degree), [r, n, p])
    const targets = reshape(sets.y, [r, n, 1])
    // Ridge: least squares on [Φ; √λ I] against [y; 0]. Without it lstsq gives the minimum-norm fit.
    const a =
      model.ridge > 0 ? concat([design, broadcastTo(mul(eye(p), Math.sqrt(model.ridge)), [r, p, p])], 1) : design
    const b = model.ridge > 0 ? concat([targets, zeros([r, p, 1])], 1) : targets
    const w = lstsq(a, b)
    return {
      grid: Float64Array.from(toFlat(matmul(polyvander(GRID, model.degree), w))),
      own: Float64Array.from(toFlat(matmul(design, w))),
    }
  }
  const k = Math.min(model.k, n)
  const grid = new Float64Array(r * GRID.length)
  const own = new Float64Array(r * n)
  for (let s = 0; s < r; s++) {
    const xs = Array.from(sets.x.subarray(s * n, (s + 1) * n), (v) => [v])
    const fitted = kNeighboursRegressor({ nNeighbors: k }).fit({ x: xs, y: sets.y.subarray(s * n, (s + 1) * n) })
    grid.set(toFlat(fitted.predict(GRID_ROWS)), s * GRID.length)
    own.set(toFlat(fitted.predict(xs)), s * n)
  }
  return { grid, own }
}

/** The decomposition of one model: totals, per-x parts, the mean fit, the truth and the fits themselves. */
export function decompose(sets: TrainingSets, model: Model, target: Target, noise: number) {
  const f = TARGET_FUNCTIONS[target]
  const truth = GRID.map(f)
  const m = GRID.length
  const fits = fitAll(sets, model)
  const rows = Array.from({ length: sets.repeats }, (_, s) => Array.from(fits.grid.subarray(s * m, (s + 1) * m)))
  const bv = biasVariance(rows, truth, noise * noise)
  let train = 0
  for (let i = 0; i < sets.y.length; i++) train += (fits.own[i] - sets.y[i]) ** 2
  const mean = GRID.map((_, j) => rows.reduce((s, row) => s + row[j], 0) / sets.repeats)
  const totals: Totals = {
    bias2: bv.bias2,
    variance: bv.variance,
    noise: bv.noise,
    error: bv.expected,
    trainError: train / sets.y.length,
  }
  return { totals, bias2: bv.bias2At, variance: bv.varianceAt, mean, truth, fits: fits.grid }
}

/** What the sweep needs: the problem, the family, its complexity values and the ridge λ of the polynomials. */
export interface SweepInput {
  readonly target: Target
  readonly noise: number
  readonly n: number
  readonly repeats: number
  readonly seed: number
  readonly family: 'polynomial' | 'knn'
  readonly values: readonly number[]
  readonly ridge: number
}

/** The totals across complexity. */
export interface Sweep {
  readonly values: number[]
  readonly bias2: number[]
  readonly variance: number[]
  readonly error: number[]
  readonly trainError: number[]
}

/** The totals across complexity, every value fitted to the same training sets. */
export function sweepStudy(input: SweepInput, progress: (fraction: number) => void = () => {}): Sweep {
  const sets = trainingSets(input.target, input.noise, input.n, input.repeats, input.seed)
  const totals = input.values.map((v, i) => {
    const model: Model =
      input.family === 'polynomial' ? { kind: 'polynomial', degree: v, ridge: input.ridge } : { kind: 'knn', k: v }
    const out = decompose(sets, model, input.target, input.noise).totals
    progress((i + 1) / input.values.length)
    return out
  })
  return {
    values: [...input.values],
    bias2: totals.map((t) => t.bias2),
    variance: totals.map((t) => t.variance),
    error: totals.map((t) => t.error),
    trainError: totals.map((t) => t.trainError),
  }
}
