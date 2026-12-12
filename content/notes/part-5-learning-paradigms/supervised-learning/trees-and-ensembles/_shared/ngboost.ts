/**
 * Natural gradient boosting (NGBoost) of a normal distribution's mean and log standard deviation, for the
 * probabilistic-boosting figure: omai's `ngboost` with natural and ordinary gradients, read back round by round, and
 * omai's quantile gradient boosting for comparison intervals.
 */
import { normal } from 'omai-engine/dists'
import { gradientBoostingRegressor, ngboost } from 'omai-engine/ensembles'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item, toArray, toFlat } from 'omai-engine/tensor'

/** The input range of the funnel data. */
export const FUNNEL_RANGE: [number, number] = [0, 5]
/** True conditional mean and standard deviation of the funnel data. */
export const funnelMean = (x: number) => 2 * Math.sin(x)
export const funnelSd = (x: number) => 0.15 + 0.35 * x
/** The grid the fitted distributions are read on. */
export const NGB_GRID = Array.from({ length: 101 }, (_, i) => (FUNNEL_RANGE[1] * i) / 100)

export type Rows = { x: number[]; y: number[] }

/** n rows with x uniform on [0, 5] and y = 2 sin x + (0.15 + 0.35 x) ε, ε standard normal: a funnel. */
export function funnelRows(n: number, seed: number, part: number): Rows {
  const g = new Generator(keyFromPath(seed, part))
  const u = toFlat(g.uniform([n]))
  const e = toFlat(g.normal([n]))
  const x = Array.from(u, (v) => FUNNEL_RANGE[1] * v)
  return { x, y: x.map((v, i) => funnelMean(v) + funnelSd(v) * e[i]) }
}

/** Mean Gaussian negative log-likelihood, without the constant ½ log 2π, of y under N(mu, exp(s)²). */
export function meanNll(mu: readonly number[], s: readonly number[], y: readonly number[]): number {
  let total = 0
  for (let i = 0; i < y.length; i++) {
    const z = (y[i] - mu[i]) / Math.exp(s[i])
    total += s[i] + 0.5 * z * z
  }
  return total / y.length
}

export type NgbOptions = {
  rounds: number
  /** Learning rate η. */
  eta: number
  maxDepth: number
  minSamplesLeaf: number
  /** Precondition each row's gradient by the inverse Fisher information diag(1/σ², 2) of (mu, log σ). */
  natural: boolean
  seed: number
}

export type NgbFit = {
  /** mu[m][j], s[m][j]: the predicted mean and log standard deviation at NGB_GRID[j] after m rounds. */
  mu: number[][]
  s: number[][]
  /** The line-search scale ρ of each round. */
  rho: number[]
  /** Mean negative log-likelihood on the training rows and on the test rows after each round (index 0: the marginal fit). */
  trainNll: number[]
  testNll: number[]
  /** The final predicted mean and log standard deviation of each test row. */
  testMu: number[]
  testS: number[]
}

/**
 * NGBoost with a normal distribution in (mu, log σ) and the log score (omai's `ngboost`, natural or ordinary gradient):
 * every row starts at the marginal fit (the mean of y and the log of its standard deviation); each round fits one
 * depth-limited regression tree per parameter to every row's gradient (preconditioned by the inverse Fisher information
 * when `natural`), chooses one scale ρ by halving from 1 until the training loss falls, and steps θ_i ← θ_i − η ρ f(x_i).
 * The parameters are read back after every round on the grid, the training rows and the test rows.
 */
export function ngboostNormal(
  train: Rows,
  test: Rows,
  opts: NgbOptions,
  progress: (f: number) => void = () => {},
): NgbFit {
  const rows = train.x.map((v) => [v])
  const model = ngboost({
    dist: 'normal',
    natural: opts.natural,
    nEstimators: opts.rounds,
    learningRate: opts.eta,
    base: { maxDepth: opts.maxDepth, minSamplesLeaf: opts.minSamplesLeaf },
  }).fit({ x: rows, y: train.y }, { key: keyFromPath(opts.seed, 60, opts.natural ? 1 : 0) })
  progress(0.8)
  const [mu0, s0] = model.params.init
  /** Per round, from round 0 (the marginal fit): each row's mean and log standard deviation. */
  const staged = (x: readonly number[]) => {
    const at = model.staged(x.map((v) => [v])).map((t) => toArray(t) as number[][])
    const column = (j: number, start: number) => [x.map(() => start), ...at.map((table) => table.map((r) => r[j]))]
    return { mu: column(0, mu0), s: column(1, s0) }
  }
  const grid = staged(NGB_GRID)
  const fit = staged(train.x)
  const held = staged(test.x)
  return {
    mu: grid.mu,
    s: grid.s,
    rho: [...model.scalings],
    trainNll: fit.mu.map((m, k) => meanNll(m, fit.s[k], train.y)),
    testNll: held.mu.map((m, k) => meanNll(m, held.s[k], test.y)),
    testMu: held.mu[held.mu.length - 1],
    testS: held.s[held.s.length - 1],
  }
}

/** z with P(Z ≤ z) = 0.95 for a standard normal Z, from omai's normal quantile function. */
export const Z95 = item(normal(0, 1).ppf(0.95))

/** The fraction of test rows inside [lower_i, upper_i]. */
export function coverage(y: readonly number[], lower: ArrayLike<number>, upper: ArrayLike<number>): number {
  let inside = 0
  y.forEach((v, i) => {
    if (v >= lower[i] && v <= upper[i]) inside += 1
  })
  return y.length ? inside / y.length : 0
}

export type ProbInput = { n: number; rounds: number; eta: number; minLeaf: number; seed: number }

export type ProbResult = {
  train: Rows
  natural: NgbFit
  ordinary: NgbFit
  /** Quantile gradient boosting at levels 0.05 and 0.95 on the grid, with the same trees, rounds and learning rate. */
  quantileLower: number[]
  quantileUpper: number[]
  /** Fraction of 2000 test rows inside each method's 90% interval. */
  cover: { natural: number; ordinary: number; quantile: number }
  /** Mean test negative log-likelihood of the true conditional distribution (the floor). */
  truthNll: number
}

/** The probabilistic-boosting study: NGBoost with natural and ordinary gradients, and quantile boosting, on funnel data. */
export function probabilisticStudy(input: ProbInput, progress: (f: number) => void = () => {}): ProbResult {
  const train = funnelRows(input.n, input.seed, 1)
  const test = funnelRows(2000, input.seed, 2)
  const opts = { rounds: input.rounds, eta: input.eta, maxDepth: 3, minSamplesLeaf: input.minLeaf, seed: input.seed }
  const natural = ngboostNormal(train, test, { ...opts, natural: true }, (f) => progress(0.4 * f))
  const ordinary = ngboostNormal(train, test, { ...opts, natural: false }, (f) => progress(0.4 + 0.4 * f))
  const quantile = (alpha: number, k: number) =>
    gradientBoostingRegressor({
      loss: 'quantile',
      alpha,
      nEstimators: input.rounds,
      learningRate: input.eta,
      maxDepth: 3,
      minSamplesLeaf: input.minLeaf,
    }).fit({ x: train.x.map((v) => [v]), y: train.y }, { key: keyFromPath(input.seed, 61, k) })
  const lo = quantile(0.05, 0)
  const hi = quantile(0.95, 1)
  progress(0.95)
  const testRows = test.x.map((v) => [v])
  const band = (f: NgbFit, sign: number) => f.testMu.map((m, i) => m + sign * Z95 * Math.exp(f.testS[i]))
  const truthNll = meanNll(
    test.x.map(funnelMean),
    test.x.map((v) => Math.log(funnelSd(v))),
    test.y,
  )
  return {
    train,
    natural,
    ordinary,
    quantileLower: Array.from(toFlat(lo.predict(NGB_GRID.map((v) => [v])))),
    quantileUpper: Array.from(toFlat(hi.predict(NGB_GRID.map((v) => [v])))),
    cover: {
      natural: coverage(test.y, band(natural, -1), band(natural, 1)),
      ordinary: coverage(test.y, band(ordinary, -1), band(ordinary, 1)),
      quantile: coverage(test.y, toFlat(lo.predict(testRows)), toFlat(hi.predict(testRows))),
    },
    truthNll,
  }
}

/**
 * Expected negative log-likelihood, without the constant, of N(mu, exp(s)²) when y ~ N(m*, σ*²):
 * s + (σ*² + (m* − mu)²) / (2 exp(2 s)). Its minimum is at mu = m*, s = log σ*.
 */
export const expectedNll = (mu: number, s: number, mStar: number, sdStar: number) =>
  s + (sdStar * sdStar + (mStar - mu) ** 2) / (2 * Math.exp(2 * s))
