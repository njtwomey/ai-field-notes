import { chi2 } from 'omai-engine/dists'
import { ordinal, ordinalProbabilities } from 'omai-engine/linear'
import { item } from 'omai-engine/tensor'
import { adjacentCategoryProbabilities, fitAdjacentCategory } from './adjacentCategory'

/**
 * Grouped ordinal data: a table of counts with one row per group (x = 0, 1, …) and one column per class. The three
 * single-score families are fitted to it by weighted maximum likelihood (the engine's `ordinal` for the cumulative and
 * continuation-ratio models, the adjacent-category stand-in for the third), and each family's binary comparisons are
 * read off the table directly.
 */

export type Family = 'cumulative' | 'continuation' | 'adjacent'

export const FAMILY_LABELS: Record<Family, string> = {
  cumulative: 'cumulative logit',
  continuation: 'continuation ratio',
  adjacent: 'adjacent category',
}

export type TableFit = {
  family: Family
  /** The shared slope on the group indicator x. */
  w: number
  /** The K − 1 intercepts θ. */
  thresholds: number[]
  logLikelihood: number
  /** Twice the log-likelihood gap to the saturated model (one free probability vector per row). */
  deviance: number
  /** The deviance's degrees of freedom, G(K − 1) − K for G groups, and its χ² p-value. */
  df: number
  pValue: number
  /** Fitted class probabilities, one row per group. */
  fitted: number[][]
}

const logit = (p: number) => Math.log(p / (1 - p))

/** The log-likelihood of the saturated model: every row keeps its observed proportions. */
export function saturatedLogLikelihood(counts: number[][]): number {
  return counts.reduce((s, row) => {
    const n = row.reduce((a, b) => a + b, 0)
    return s + row.reduce((t, c) => t + (c > 0 ? c * Math.log(c / n) : 0), 0)
  }, 0)
}

/**
 * The observed binary log-odds of one row at each level k = 1, …, K − 1, in each family's own comparison: logit of
 * y ≤ k (cumulative), logit of y = k among y ≥ k (continuation ratio), log of P(y = k + 1)/P(y = k) (adjacent category).
 */
export function levelLogOdds(row: number[], family: Family): number[] {
  const n = row.reduce((a, b) => a + b, 0)
  return row.slice(0, -1).map((c, k) => {
    if (family === 'adjacent') return Math.log(row[k + 1] / c)
    const upTo = row.slice(0, k + 1).reduce((a, b) => a + b, 0)
    if (family === 'cumulative') return logit(upTo / n)
    const atLeast = row.slice(k).reduce((a, b) => a + b, 0)
    return logit(c / atLeast)
  })
}

/**
 * The observed effect of moving from row 0 to row 1 at each level, on the scale of the family's slope w: the change in
 * the level's log-odds, with the sign flipped for the cumulative and continuation-ratio families (whose logits are
 * θ_k − wx). A family fits the table exactly when its effects are equal at every level.
 */
export function levelEffects(counts: number[][], family: Family): number[] {
  const a = levelLogOdds(counts[0], family)
  const b = levelLogOdds(counts[1], family)
  return a.map((v, k) => (family === 'adjacent' ? b[k] - v : v - b[k]))
}

/** Fit one family to the table with a single slope on the group index x = 0, 1, …. */
export function fitTable(counts: number[][], family: Family): TableFit {
  const k = counts[0].length
  const x: number[][] = []
  const y: number[] = []
  const weights: number[] = []
  counts.forEach((row, g) =>
    row.forEach((c, cls) => {
      x.push([g])
      y.push(cls)
      weights.push(c)
    }),
  )
  const groups = counts.map((_, g) => g)
  let w: number
  let thresholds: number[]
  let logLikelihood: number
  let flat: Float64Array
  if (family === 'adjacent') {
    const f = fitAdjacentCategory(x, y, k, { weights })
    ;[w, thresholds, logLikelihood] = [f.coef[0], f.thresholds, f.logLikelihood]
    flat = adjacentCategoryProbabilities(
      groups.map((g) => g * w),
      thresholds,
    )
  } else {
    const mode = family === 'cumulative' ? 'cumulative' : 'sequential'
    const p = ordinal({ mode }).fit({ x, y, weights }).params
    ;[w, thresholds, logLikelihood] = [p.coef[0], p.thresholds, p.logLikelihood]
    flat = ordinalProbabilities(
      groups.map((g) => g * w),
      thresholds,
      'logit',
      mode,
    )
  }
  const fitted = groups.map((g) => Array.from(flat.subarray(g * k, (g + 1) * k)))
  const deviance = Math.max(0, 2 * (saturatedLogLikelihood(counts) - logLikelihood))
  const df = counts.length * (k - 1) - k
  return {
    family,
    w,
    thresholds,
    logLikelihood,
    deviance,
    df,
    pValue: item(chi2(df).sf(deviance)),
    fitted,
  }
}
