/**
 * Bayesian online changepoint detection as the run-length figure steps it (Adams and MacKay, 2007): the exact
 * recursion over the run length for any segment model given as omai-engine `SegmentOps`, pruned by probability and
 * count; the run-length posterior after each observation in the convention of the paper's figures, where r = 0 is a
 * change just after x_t (mass H under a constant hazard H) and r ≥ 1 counts the observations of the current run; the
 * one-step predictive density on a grid and its mean and variance; changepoints backtracked from the MAP run lengths;
 * and the autoregressive segment model, a normal–inverse-gamma regression on the last p values and an intercept.
 *
 * Stands in for missing engine functions (OMAI_ENGINE_GAPS.md DY-4): omai-engine's `bocpdAlgorithm` takes only its
 * built-in segment kinds (its autoregression is AR(1) with known noise), counts run lengths from 1, gives no
 * predictive density on a grid and thresholds its changepoints rather than backtracking them. The scalar segment
 * models (normal with known variance, normal–gamma, Poisson–gamma) are omai-engine's `segmentOps`.
 */
import { segmentOps, type ConjugateModel, type RunStats, type SegmentOps } from 'omai-engine/dynamics/filtering'
import { lgamma } from 'omai-engine/numerics/special'
import { item } from 'omai-engine/tensor'

export type { ConjugateModel, SegmentOps } from 'omai-engine/dynamics/filtering'

/** The segment model of a conjugate kind: omai-engine's operations. */
export const conjugateOps = (model: ConjugateModel): SegmentOps => segmentOps(model)

const LOG_PI = Math.log(Math.PI)
const lg = (x: number) => item(lgamma(x))

/** log of the Student t density with `nu` degrees of freedom, location `loc` and squared scale `scale2` at y. */
function studentLog(y: number, nu: number, loc: number, scale2: number): number {
  return (
    lg((nu + 1) / 2) -
    lg(nu / 2) -
    0.5 * (Math.log(nu * scale2) + LOG_PI) -
    ((nu + 1) / 2) * Math.log1p((y - loc) ** 2 / (nu * scale2))
  )
}

/** The variance of that Student t; its squared scale where the variance is infinite (as omai's segment models do). */
const studentVariance = (nu: number, scale2: number) => (nu > 2 ? (scale2 * nu) / (nu - 2) : scale2)

/**
 * An autoregressive segment of order p: observation t is `series[t + order]`, regressed on the p values before it
 * and an intercept, y = zᵀw + ε with ε ~ N(0, σ²), under the normal–inverse-gamma prior w | σ² ~ N(0, σ² s² I) and
 * σ² ~ InvGamma(α, β). Each run keeps the posterior mean w and scaled covariance V by recursive least squares; the
 * predictive is Student t with 2α degrees of freedom, location zᵀw and squared scale β(1 + zᵀVz)/α (Bishop, 2006,
 * §3.3). The run's statistics are [w (p + 1), V ((p + 1)²), α, β].
 *
 * @param series The whole series; observation t reads its regressors from it, so the predictive of the observation
 *   after the last one is defined too.
 * @param options The order p, the prior standard deviation s of each weight (in units of the noise) and the
 *   inverse-gamma shape α and scale β.
 * @returns The segment model's operations.
 */
export function autoregressionOps(
  series: readonly number[],
  { order, priorScale = 1, alpha = 1, beta = 1 }: { order: number; priorScale?: number; alpha?: number; beta?: number },
): SegmentOps {
  const p = order + 1
  const regressors = (t: number) => {
    const z = Array.from({ length: order }, (_, k) => series[t + order - 1 - k] ?? 0)
    z.push(1)
    return z
  }
  const moments = (r: RunStats, t: number) => {
    const z = regressors(t)
    const s = r.stats
    const Vz = new Float64Array(p)
    let loc = 0
    for (let i = 0; i < p; i++) {
      loc += z[i] * s[i]
      let acc = 0
      for (let j = 0; j < p; j++) acc += s[p + i * p + j] * z[j]
      Vz[i] = acc
    }
    let quad = 0
    for (let i = 0; i < p; i++) quad += z[i] * Vz[i]
    const a = s[p + p * p]
    const b = s[p + p * p + 1]
    return { loc, quad, Vz, a, b, scale2: (b * (1 + quad)) / a }
  }
  return {
    fresh: (start) => {
      const stats = new Array<number>(p + p * p + 2).fill(0)
      for (let i = 0; i < p; i++) stats[p + i * p + i] = priorScale * priorScale
      stats[p + p * p] = alpha
      stats[p + p * p + 1] = beta
      return { start, length: 0, stats }
    },
    logPredictive: (r, y, at) => {
      const m = moments(r, at.t)
      return studentLog(y, 2 * m.a, m.loc, m.scale2)
    },
    predictiveMean: (r, at) => moments(r, at.t).loc,
    predictiveVariance: (r, at) => {
      const m = moments(r, at.t)
      return studentVariance(2 * m.a, m.scale2)
    },
    update: (r, y, at) => {
      const { loc, quad, Vz, a, b } = moments(r, at.t)
      const c = 1 + quad
      const e = y - loc
      const s = r.stats
      const stats = new Array<number>(p + p * p + 2)
      for (let i = 0; i < p; i++) {
        stats[i] = s[i] + (Vz[i] * e) / c
        for (let j = 0; j < p; j++) stats[p + i * p + j] = s[p + i * p + j] - (Vz[i] * Vz[j]) / c
      }
      stats[p + p * p] = a + 0.5
      stats[p + p * p + 1] = b + (e * e) / (2 * c)
      return { start: r.start, length: r.length + 1, stats }
    },
  }
}

/** One run-length hypothesis: its log posterior probability and its run's statistics (`run.length` is r). */
export interface Hypothesis {
  readonly logp: number
  readonly run: RunStats
}

/** The filter after t observations. */
export interface FilterState {
  /** Observations absorbed. */
  readonly t: number
  /** p(r_t | x_1..x_t) over the run lengths kept, ascending in r (r = 0 first once a step is done). */
  readonly hyps: readonly Hypothesis[]
  /** The most probable run length. */
  readonly map: number
  /** log p(x_t | x_1..x_t−1), 0 before the first observation. */
  readonly logPredictive: number
  /** log p(x_1..x_t), up to the mass discarded by pruning. */
  readonly logEvidence: number
}

/** The filter's knobs: a constant hazard H, and pruning below `threshold` probability and beyond `maxRuns` runs. */
export interface FilterOptions {
  readonly hazard: number
  readonly threshold?: number
  readonly maxRuns?: number
}

/** log Σ exp(v). */
function logSumExp(v: readonly number[]): number {
  let top = -Infinity
  for (const x of v) if (x > top) top = x
  if (top === -Infinity) return top
  let s = 0
  for (const x of v) s += Math.exp(x - top)
  return top + Math.log(s)
}

/** The state before any observation: all mass on r = 0, the prior's run. */
export function filterStart(ops: SegmentOps): FilterState {
  return { t: 0, hyps: [{ logp: 0, run: ops.fresh(0) }], map: 0, logPredictive: 0, logEvidence: 0 }
}

/**
 * Absorb observation x_t (index t = state.t): every run grows with probability 1 − H, or all runs feed one change
 * (r = 0, a fresh run from the prior), weighted by each run's predictive of x_t; then runs below the threshold are
 * dropped (the most probable is always kept), then all but the `maxRuns` most probable, and the rest renormalised.
 *
 * @param ops The segment model.
 * @param state The state before x_t.
 * @param x The observation's value.
 * @param prev The observation before it (read by models that regress on it), 0 at the start.
 * @param options The hazard and the pruning.
 * @returns The state after x_t.
 */
export function filterStep(
  ops: SegmentOps,
  state: FilterState,
  x: number,
  prev: number,
  { hazard, threshold = 0, maxRuns = Infinity }: FilterOptions,
): FilterState {
  const at = { t: state.t, prev }
  const R = state.hyps.length
  const joint = new Array<number>(R + 1)
  const reset = new Array<number>(R)
  state.hyps.forEach((h, i) => {
    const a = h.logp + ops.logPredictive(h.run, x, at)
    joint[i + 1] = a + Math.log1p(-hazard)
    reset[i] = a + Math.log(hazard)
  })
  joint[0] = logSumExp(reset)
  const evidence = logSumExp(joint)
  for (let i = 0; i <= R; i++) joint[i] -= evidence
  const runs = [ops.fresh(state.t + 1), ...state.hyps.map((h) => ops.update(h.run, x, at))]
  let best = 0
  for (let i = 1; i <= R; i++) if (joint[i] > joint[best]) best = i
  const logThreshold = threshold > 0 ? Math.log(threshold) : -Infinity
  let keep: number[] = []
  for (let i = 0; i <= R; i++) if (i === best || joint[i] >= logThreshold) keep.push(i)
  if (keep.length > maxRuns)
    keep = [...keep]
      .sort((a, b) => joint[b] - joint[a])
      .slice(0, Math.max(1, maxRuns))
      .sort((a, b) => a - b)
  const mass = keep.length < R + 1 ? logSumExp(keep.map((i) => joint[i])) : 0
  const hyps = keep.map((i) => ({ logp: joint[i] - mass, run: runs[i] }))
  let top = 0
  for (let i = 1; i < hyps.length; i++) if (hyps[i].logp > hyps[top].logp) top = i
  return {
    t: state.t + 1,
    hyps,
    map: hyps[top].run.length,
    logPredictive: evidence,
    logEvidence: state.logEvidence + evidence,
  }
}

/** The run-length posterior as a dense row p(r_t = 0 .. length − 1 | x_1..x_t); untracked and longer runs are 0. */
export function runLengthRow(state: FilterState, length: number): Float64Array {
  const out = new Float64Array(length)
  for (const h of state.hyps) if (h.run.length < length) out[h.run.length] = Math.exp(h.logp)
  return out
}

/** P(lo ≤ r_t < hi | x_1..x_t). */
export function runLengthMass(state: FilterState, lo: number, hi = Infinity): number {
  let mass = 0
  for (const h of state.hyps) if (h.run.length >= lo && h.run.length < hi) mass += Math.exp(h.logp)
  return Math.min(1, mass)
}

/**
 * The one-step predictive of observation t = state.t, a mixture over the run lengths: its density at each value of
 * `levels` (a probability mass for counts at integer levels).
 */
export function predictiveDensity(
  ops: SegmentOps,
  state: FilterState,
  levels: readonly number[],
  prev: number,
): number[] {
  const at = { t: state.t, prev }
  return levels.map((v) => Math.exp(logSumExp(state.hyps.map((h) => h.logp + ops.logPredictive(h.run, v, at)))))
}

/** The mean and variance of that mixture (by the law of total variance). */
export function forecast(ops: SegmentOps, state: FilterState, prev: number): { mean: number; variance: number } {
  const at = { t: state.t, prev }
  let mean = 0
  let second = 0
  for (const h of state.hyps) {
    const w = Math.exp(h.logp)
    const m = ops.predictiveMean(h.run, at)
    mean += w * m
    second += w * (ops.predictiveVariance(h.run, at) + m * m)
  }
  return { mean, variance: second - mean * mean }
}

/**
 * Changepoints read from the MAP run lengths after observations 0 .. n − 1 by backtracking: the last segment begins
 * at s = n − map[n − 1], the one before it at s − map[s − 1], and so on, so a transient dip of the MAP run length that
 * a later run overrules leaves no changepoint.
 *
 * @param map The MAP run length after each observation.
 * @returns The 0-based indices where a segment begins, ascending, without 0.
 */
export function backtrackChangepoints(map: readonly number[]): number[] {
  const starts: number[] = []
  let t = map.length - 1
  while (t >= 0) {
    const start = t + 1 - Math.min(map[t], t + 1)
    if (start <= 0) break
    starts.push(start)
    t = start - 1
  }
  return starts.reverse()
}
