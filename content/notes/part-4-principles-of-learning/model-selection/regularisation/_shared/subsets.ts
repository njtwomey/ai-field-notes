/**
 * Subset searches and forward stagewise regression composed from engine calls, for the best-subset and stepwise figures.
 * Every subset of the predictors is fitted by least squares (`lstsq` on the centred design, so the intercept is
 * unpenalised); best subset, forward and backward stepwise read that table of fits, so the greedy searches visit every
 * size from 0 to p. Forward stagewise moves one coefficient by ε at a time from the Gram matrix XᵀX and Xᵀy (`matmul`).
 */
import { lstsq } from 'omai-engine/numerics/linalg'
import { matmul, mean, reshape, sub, take, toFlat, transpose, type Value } from 'omai-engine/tensor'

/** Least-squares fits of every subset of the columns, indexed by the bit mask of the subset. */
export interface SubsetTable {
  readonly p: number
  /** The residual sum of squares of each subset (the intercept fitted). */
  readonly rss: Float64Array
  /** The coefficients of each subset, p values (zero outside the subset). */
  readonly coef: Float64Array[]
  /** The intercept of each subset, ȳ − x̄ᵀw. */
  readonly intercept: Float64Array
}

/** The members of a subset given by its bit mask, ascending. */
export const membersOf = (mask: number, p: number) =>
  Array.from({ length: p }, (_, j) => j).filter((j) => (mask >> j) & 1)
/** The size of a subset given by its bit mask. */
export const sizeOf = (mask: number) => {
  let k = 0
  for (let m = mask; m > 0; m >>= 1) k += m & 1
  return k
}

/** Fit every subset of the p columns of x (n × p) to y by least squares with an intercept. */
export function subsetTable(x: Value, y: Value): SubsetTable {
  const n = x.shape[0] ?? 0
  const p = x.shape[1] ?? 0
  const xMean = toFlat(mean(x, 0))
  const yMean = toFlat(mean(y))[0]
  const xc = sub(x, reshape(mean(x, 0), [1, p]))
  const yc = sub(y, yMean)
  const ycFlat = toFlat(yc)
  const count = 2 ** p
  const rss = new Float64Array(count)
  const coef: Float64Array[] = []
  const intercept = new Float64Array(count)
  for (let mask = 0; mask < count; mask++) {
    const members = membersOf(mask, p)
    const w = new Float64Array(p)
    let r = 0
    if (members.length === 0) {
      for (let i = 0; i < n; i++) r += ycFlat[i] ** 2
    } else {
      const cols = take(xc, members, 1)
      const fit = toFlat(lstsq(cols, yc))
      members.forEach((j, a) => (w[j] = fit[a]))
      const residual = toFlat(sub(yc, reshape(matmul(cols, fit), [n])))
      for (let i = 0; i < n; i++) r += residual[i] ** 2
    }
    rss[mask] = r
    coef.push(w)
    intercept[mask] = yMean - w.reduce((a, v, j) => a + v * xMean[j], 0)
  }
  return { p, rss, coef, intercept }
}

/** The best subset of each size 0 to p: its mask (ties to the first in mask order). */
export function bestSubsets(table: SubsetTable): number[] {
  const best = new Array<number>(table.p + 1).fill(-1)
  for (let mask = 0; mask < table.rss.length; mask++) {
    const k = sizeOf(mask)
    if (best[k] < 0 || table.rss[mask] < table.rss[best[k]]) best[k] = mask
  }
  return best
}

/**
 * Forward or backward stepwise selection by residual sum of squares, through every size: from the empty (full) set,
 * add (remove) the predictor that lowers the RSS most at each step. Returns the mask of each size 0 to p.
 */
export function stepwiseSubsets(table: SubsetTable, direction: 'forward' | 'backward'): number[] {
  const { p, rss } = table
  const bySize = new Array<number>(p + 1).fill(0)
  let mask = direction === 'forward' ? 0 : 2 ** p - 1
  bySize[sizeOf(mask)] = mask
  for (let step = 0; step < p; step++) {
    let next = -1
    for (let j = 0; j < p; j++) {
      const inside = (mask >> j) & 1
      if ((direction === 'forward') === Boolean(inside)) continue
      const candidate = mask ^ (1 << j)
      if (next < 0 || rss[candidate] < rss[next]) next = candidate
    }
    mask = next
    bySize[sizeOf(mask)] = mask
  }
  return bySize
}

/** A forward stagewise path from {@link forwardStagewise}. */
export interface StagewisePath {
  /** One row per feature, one column per step (the start included). */
  readonly coef: number[][]
  /** ‖w‖₁ at each step. */
  readonly l1: number[]
  /** The feature moved at each step. */
  readonly features: number[]
  /** Whether it stopped because no step of size ε lowers the residual sum of squares. */
  readonly converged: boolean
}

/**
 * Incremental forward stagewise regression (Hastie, Tibshirani and Friedman, ESL §3.8.1) on centred data: at each step
 * move the coefficient of the feature most correlated with the residual by ε in the direction of the correlation; stop
 * when that move would no longer lower the residual sum of squares (|correlation| < ε Hⱼⱼ / 2) or after `steps`.
 */
export function forwardStagewise(
  x: Value,
  y: Value,
  options: { readonly epsilon: number; readonly steps: number },
): StagewisePath {
  const p = x.shape[1] ?? 0
  const xc = sub(x, reshape(mean(x, 0), [1, p]))
  const yc = sub(y, mean(y))
  const H = toFlat(matmul(transpose(xc), xc))
  const corr = Float64Array.from(toFlat(matmul(transpose(xc), yc)))
  const w = new Float64Array(p)
  const snapshots: Float64Array[] = [w.slice()]
  const features: number[] = []
  let converged = false
  for (let t = 0; t < options.steps; t++) {
    let j = -1
    let top = 0
    for (let k = 0; k < p; k++) {
      if (Math.abs(corr[k]) > top) {
        top = Math.abs(corr[k])
        j = k
      }
    }
    if (j < 0 || top < (options.epsilon * H[j * p + j]) / 2) {
      converged = true
      break
    }
    const delta = options.epsilon * Math.sign(corr[j])
    w[j] += delta
    for (let k = 0; k < p; k++) corr[k] -= delta * H[k * p + j]
    snapshots.push(w.slice())
    features.push(j)
  }
  return {
    coef: Array.from({ length: p }, (_, j) => snapshots.map((s) => s[j])),
    l1: snapshots.map((s) => s.reduce((a, v) => a + Math.abs(v), 0)),
    features,
    converged,
  }
}
