/**
 * Natural gradient boosting (NGBoost) of a normal distribution's mean and log standard deviation, for the
 * probabilistic-boosting figure, composed from omai: the per-row gradients of the Gaussian negative log-likelihood by
 * omai's autodiff (`gaussianNll`), one omai regression tree (`decisionTreeRegressor`) per parameter per round, and omai's
 * quantile gradient boosting for comparison intervals.
 */
import { grad } from 'omai-engine/autodiff'
import { normal } from 'omai-engine/dists'
import { gradientBoostingRegressor } from 'omai-engine/ensembles'
import { gaussianNll } from 'omai-engine/losses'
import { Generator, keyFromPath } from 'omai-engine/random'
import { exp, item, mul, type Tensor, tensor, toFlat } from 'omai-engine/tensor'
import { decisionTreeRegressor, treeOutputs } from 'omai-engine/trees'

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

/**
 * Per-row gradients of the summed Gaussian negative log-likelihood with respect to each row's mean mu_i and log
 * standard deviation s_i, by omai's autodiff through `gaussianNll` with variance exp(2 s).
 */
export function nllGradients(
  mu: readonly number[],
  s: readonly number[],
  y: readonly number[],
): { gMu: number[]; gS: number[] } {
  const loss = (p: unknown) => {
    const q = p as { mu: Tensor; s: Tensor }
    return gaussianNll(q.mu, [...y], exp(mul(q.s, 2)), { reduction: 'sum' })
  }
  const g = grad(loss)({ mu: tensor([...mu]), s: tensor([...s]) }) as { mu: Tensor; s: Tensor }
  return { gMu: Array.from(toFlat(g.mu)), gS: Array.from(toFlat(g.s)) }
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
 * Stand-in for a missing engine function (`ngboost`, see OMAI_ENGINE_GAPS.md): NGBoost with a normal distribution in
 * (mu, log σ) and the log score. Start every row at the marginal fit (the mean of y and the log of its standard
 * deviation); each round, take every row's gradient of the negative log-likelihood, precondition it by the inverse
 * Fisher information when `natural`, fit one depth-limited regression tree per parameter to it, choose one scale ρ by
 * halving from 1 until the training loss falls, and step θ_i ← θ_i − η ρ f(x_i).
 */
export function ngboostNormal(
  train: Rows,
  test: Rows,
  opts: NgbOptions,
  progress: (f: number) => void = () => {},
): NgbFit {
  const n = train.y.length
  const rows = train.x.map((v) => [v])
  const testRows = test.x.map((v) => [v])
  const gridRows = NGB_GRID.map((v) => [v])
  const ybar = train.y.reduce((a, v) => a + v, 0) / n
  const s0 = 0.5 * Math.log(train.y.reduce((a, v) => a + (v - ybar) ** 2, 0) / n)
  let mu = new Array<number>(n).fill(ybar)
  let s = new Array<number>(n).fill(s0)
  let tMu = new Array<number>(test.y.length).fill(ybar)
  let tS = new Array<number>(test.y.length).fill(s0)
  let gMuGrid = NGB_GRID.map(() => ybar)
  let gSGrid = NGB_GRID.map(() => s0)
  const out: NgbFit = {
    mu: [gMuGrid],
    s: [gSGrid],
    rho: [],
    trainNll: [meanNll(mu, s, train.y)],
    testNll: [meanNll(tMu, tS, test.y)],
    testMu: [],
    testS: [],
  }
  const tree = { maxDepth: opts.maxDepth, minSamplesLeaf: opts.minSamplesLeaf }
  for (let m = 0; m < opts.rounds; m++) {
    const { gMu, gS } = nllGradients(mu, s, train.y)
    // Fisher information of N(mu, σ²) in (mu, log σ) is diag(1/σ², 2): the natural gradient is (σ² g_mu, g_s / 2).
    const dMu = opts.natural ? gMu.map((v, i) => v * Math.exp(2 * s[i])) : gMu
    const dS = opts.natural ? gS.map((v) => v / 2) : gS
    const fitMu = decisionTreeRegressor(tree).fit({ x: rows, y: dMu }, { key: keyFromPath(opts.seed, 60, m, 0) }).params
    const fitS = decisionTreeRegressor(tree).fit({ x: rows, y: dS }, { key: keyFromPath(opts.seed, 60, m, 1) }).params
    const fMu = toFlat(treeOutputs(fitMu, rows))
    const fS = toFlat(treeOutputs(fitS, rows))
    const before = meanNll(mu, s, train.y)
    let rho = 1
    for (let k = 0; k < 40; k++) {
      const after = meanNll(
        mu.map((v, i) => v - rho * fMu[i]),
        s.map((v, i) => v - rho * fS[i]),
        train.y,
      )
      if (Number.isFinite(after) && after < before) break
      rho /= 2
    }
    const step = opts.eta * rho
    mu = mu.map((v, i) => v - step * fMu[i])
    s = s.map((v, i) => v - step * fS[i])
    const oMu = toFlat(treeOutputs(fitMu, testRows))
    const oS = toFlat(treeOutputs(fitS, testRows))
    tMu = tMu.map((v, i) => v - step * oMu[i])
    tS = tS.map((v, i) => v - step * oS[i])
    const qMu = toFlat(treeOutputs(fitMu, gridRows))
    const qS = toFlat(treeOutputs(fitS, gridRows))
    gMuGrid = gMuGrid.map((v, j) => v - step * qMu[j])
    gSGrid = gSGrid.map((v, j) => v - step * qS[j])
    out.mu.push(gMuGrid)
    out.s.push(gSGrid)
    out.rho.push(rho)
    out.trainNll.push(meanNll(mu, s, train.y))
    out.testNll.push(meanNll(tMu, tS, test.y))
    if (m % 10 === 0) progress(m / opts.rounds)
  }
  out.testMu = tMu
  out.testS = tS
  return out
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
