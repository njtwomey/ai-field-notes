/**
 * RuleFit (Friedman and Popescu 2008, "Predictive learning via rule ensembles", Annals of Applied Statistics 2(3), §3,
 * §5 and §6) along a lasso path. Every node of every tree except the root defines a 0/1 rule, the conjunction of the
 * splits on the path to it (omai `treeRules` on omai `treeModel`); rules with the same coverage of the training rows
 * are merged (the first kept) and rules covering no row or every row are dropped. Each input x_j also enters as a linear
 * term, winsorised to its β and 1 − β quantiles (omai `quantile`, linear interpolation) and scaled by 0.4/sd(l_j), so
 * that it meets the penalty on the footing of a rule of average support. The coefficients come from omai `enetPath`
 * (the lasso, squared error over 2n) on a log grid of penalties; importances are |a_k| √(s_k(1 − s_k)) for a rule of
 * support s_k and |b_j| sd(l_j) for a linear term (equations 28 and 29), b_j on the scale of the winsorised input.
 *
 * Stands in for a missing engine function: omai `ruleFit` fits one penalty on a tree ensemble of its own and keeps only
 * the surviving terms (wanted in `omai-engine/explain`: `ensembleRules(trees)` over any fitted trees, and
 * `ruleFitPath(data, rules, { linear, beta, nAlphas, eps })` returning the penalties, the coefficients and intercept
 * per penalty, the rules' supports and the linear terms' limits and scales, with `ruleFitPredict` and
 * `ruleImportances` at a penalty).
 */
import { treeRules } from 'omai-engine/explain'
import { enetPath } from 'omai-engine/linear'
import { quantile } from 'omai-engine/stats'
import { type FittedTree, treeModel } from 'omai-engine/trees'
import { type RuleRows, satisfies, simplifyRule } from './rule-conditions'
import type { Interval } from './rule-figures'

/** A rule of the ensemble: its conditions, one interval per feature, and the tree it came from. */
export type EnsembleRule = { conditions: Interval[]; tree: number }

/** The rules of every non-root node of every tree, tree by tree, in omai `treeRules` order. */
export function ensembleRules(trees: readonly FittedTree[]): EnsembleRule[] {
  return trees.flatMap((t, m) =>
    treeRules(treeModel(t)).map((rule) => ({
      conditions: simplifyRule(
        rule.map((c) =>
          c.op === '<='
            ? { feature: c.feature, lower: -Infinity, upper: c.threshold }
            : { feature: c.feature, lower: c.threshold, upper: Infinity },
        ),
      ),
      tree: m,
    })),
  )
}

/** The winsorising limits, moments and scales of the linear terms. */
export type LinearTerms = { lower: number[]; upper: number[]; mean: number[]; sd: number[]; scale: number[] }

/** The β and 1 − β quantiles of each feature, and the mean, sd (divisor n) and scale 0.4/sd of the clipped feature. */
export function linearTerms(rows: RuleRows, beta = 0.025): LinearTerms {
  const d = rows.length > 0 ? rows[0].length : 0
  const out: LinearTerms = { lower: [], upper: [], mean: [], sd: [], scale: [] }
  for (let j = 0; j < d; j++) {
    const v = rows.map((r) => r[j])
    const lo = quantile(v, beta)
    const hi = quantile(v, 1 - beta)
    const w = v.map((x) => Math.min(hi, Math.max(lo, x)))
    const mean = w.reduce((a, b) => a + b, 0) / w.length
    const sd = Math.sqrt(w.reduce((a, b) => a + (b - mean) ** 2, 0) / w.length)
    out.lower.push(lo)
    out.upper.push(hi)
    out.mean.push(mean)
    out.sd.push(sd)
    out.scale.push(sd > 0 ? 0.4 / sd : 0)
  }
  return out
}

/** A fitted RuleFit path. */
export type RuleFitPath = {
  /** The rules of the design after merging, in the order given. */
  rules: EnsembleRule[]
  /** The support of each rule on the training rows. */
  support: number[]
  /** The linear terms, or null when left out. */
  linear: LinearTerms | null
  /** The penalties α, decreasing. */
  alphas: number[]
  /** `coef[t][k]`: term k (rules first, then the linear terms on the scaled design) at penalty t. */
  coef: number[][]
  intercept: number[]
  /** The number of nonzero coefficients per penalty. */
  nonzero: number[]
}

/** Options of `ruleFitPath`. */
export type RuleFitOptions = {
  /** Add the linear terms (default true), winsorised at β (default 0.025). */
  linear?: boolean
  beta?: number
  /** Penalties on the grid (default 40), spanning this many decades below the smallest that zeroes all (default 3). */
  count?: number
  span?: number
  /** Coordinate-descent tolerance (default 1e-6) and most sweeps per penalty (default 2000). */
  tolerance?: number
  maxSteps?: number
}

/** The value of linear term j on a row: the clipped input times its scale. */
const linearValue = (lin: LinearTerms, j: number, x: number) =>
  lin.scale[j] * Math.min(lin.upper[j], Math.max(lin.lower[j], x))

/** The lasso path over the rules (merged by coverage) and the linear terms (see the module comment). */
export function ruleFitPath(
  rows: RuleRows,
  y: ArrayLike<number>,
  rules: readonly EnsembleRule[],
  options: RuleFitOptions = {},
): RuleFitPath {
  const n = rows.length
  const seen = new Set<string>()
  const kept: EnsembleRule[] = []
  const columns: Uint8Array[] = []
  const support: number[] = []
  for (const rule of rules) {
    const col = new Uint8Array(n)
    let s = 0
    for (let i = 0; i < n; i++) {
      if (satisfies(rows[i], rule.conditions)) {
        col[i] = 1
        s++
      }
    }
    if (s === 0 || s === n) continue
    const key = col.join('')
    if (seen.has(key)) continue
    seen.add(key)
    kept.push(rule)
    columns.push(col)
    support.push(s / n)
  }
  const lin = options.linear === false ? null : linearTerms(rows, options.beta ?? 0.025)
  const x = rows.map((row, i) => {
    const out = columns.map((c) => c[i])
    if (lin) for (let j = 0; j < lin.scale.length; j++) out.push(linearValue(lin, j, row[j]))
    return out
  })
  const path = enetPath(
    { x, y: Array.from(y) },
    {
      nAlphas: options.count ?? 40,
      eps: 10 ** -(options.span ?? 3),
      tol: options.tolerance ?? 1e-6,
      maxIter: options.maxSteps ?? 2000,
    },
  )
  const coef = path.coefs.map((c) => Array.from(c))
  return {
    rules: kept,
    support,
    linear: lin,
    alphas: [...path.alphas],
    coef,
    intercept: [...path.intercepts],
    nonzero: coef.map((c) => c.filter((v) => v !== 0).length),
  }
}

/** The predictions of the fit at penalty index t. */
export function ruleFitPredict(fit: RuleFitPath, t: number, rows: RuleRows): number[] {
  const w = fit.coef[t]
  const nz = w.flatMap((v, k) => (v !== 0 ? [k] : []))
  const K = fit.rules.length
  return rows.map((row) => {
    let s = fit.intercept[t]
    for (const k of nz) {
      if (k < K) s += satisfies(row, fit.rules[k].conditions) ? w[k] : 0
      else if (fit.linear) s += w[k] * linearValue(fit.linear, k - K, row[k - K])
    }
    return s
  })
}

/** One nonzero term of a fit with its coefficient and importance. */
export type RuleFitTerm =
  | { kind: 'rule'; index: number; conditions: Interval[]; support: number; coefficient: number; importance: number }
  | { kind: 'linear'; index: number; feature: number; coefficient: number; importance: number }

/** The nonzero terms at penalty index t, most important first (see the module comment). */
export function ruleImportances(fit: RuleFitPath, t: number): RuleFitTerm[] {
  const K = fit.rules.length
  const out: RuleFitTerm[] = []
  fit.coef[t].forEach((v, k) => {
    if (v === 0) return
    if (k < K) {
      const s = fit.support[k]
      out.push({
        kind: 'rule',
        index: k,
        conditions: fit.rules[k].conditions,
        support: s,
        coefficient: v,
        importance: Math.abs(v) * Math.sqrt(s * (1 - s)),
      })
    } else if (fit.linear) {
      const j = k - K
      const b = v * fit.linear.scale[j]
      out.push({ kind: 'linear', index: k, feature: j, coefficient: b, importance: Math.abs(b) * fit.linear.sd[j] })
    }
  })
  return out.sort((a, b) => b.importance - a.importance)
}
