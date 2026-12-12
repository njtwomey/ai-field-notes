/**
 * Rule quality measures on coverage space for the rule-induction figures: every measure is a function of the covered
 * positives `p` and negatives `n` out of `P` and `N` (Fürnkranz and Flach 2005). Precision, the Laplace estimate,
 * the m-estimate, rule accuracy and weighted relative accuracy are omai `ruleQuality`, CN2's likelihood ratio is omai
 * `likelihoodRatio` and FOIL gain is omai `foilGain`; coverage and RIPPER's pruning value are one-line formulas.
 *
 * Stands in for a missing engine function (OMAI_ENGINE_GAPS.md ST-2: `ruleQuality` with `'foil-gain'`, coverage and
 * the pruning value from counts, and `RULE_HEURISTICS` display names).
 */
import { foilGain } from 'omai-engine/logic/ilp'
import { likelihoodRatio, ruleQuality as omaiRuleQuality } from 'omai-engine/rules'

/** The counts a rule is scored by: covered positives `p` and negatives `n`, out of `P` and `N`. */
export type RuleCounts = { p: number; n: number; P: number; N: number }

/** The measures `ruleQuality` knows. */
export type RuleMeasure =
  | 'coverage'
  | 'precision'
  | 'laplace'
  | 'm-estimate'
  | 'rule-accuracy'
  | 'wracc'
  | 'foil-gain'
  | 'likelihood-ratio'
  | 'ripper-prune'

/** Parameters: the m-estimate's `m` (default 2), the Laplace class count (default 2), FOIL's parent `(p0, n0)`. */
export type RuleMeasureOptions = { m?: number; classes?: number; parent?: { p: number; n: number } }

/** The measures in a fixed order, each with a display name and its formula in TeX. */
export const RULE_MEASURES: readonly { key: RuleMeasure; name: string; tex: string }[] = [
  { key: 'coverage', name: 'coverage', tex: '\\frac{p + n}{P + N}' },
  { key: 'precision', name: 'precision', tex: '\\frac{p}{p + n}' },
  { key: 'laplace', name: 'Laplace estimate', tex: '\\frac{p + 1}{p + n + 2}' },
  { key: 'm-estimate', name: 'm-estimate', tex: '\\frac{p + m P/(P + N)}{p + n + m}' },
  { key: 'rule-accuracy', name: 'rule accuracy', tex: '\\frac{p + N - n}{P + N}' },
  {
    key: 'wracc',
    name: 'weighted relative accuracy',
    tex: '\\frac{p + n}{P + N} \\left(\\frac{p}{p + n} - \\frac{P}{P + N}\\right)',
  },
  {
    key: 'foil-gain',
    name: 'FOIL gain',
    tex: 'p \\left(\\log_2 \\frac{p}{p + n} - \\log_2 \\frac{P}{P + N}\\right)',
  },
  {
    key: 'likelihood-ratio',
    name: 'likelihood ratio (CN2)',
    tex: '2 \\left[p \\ln \\frac{p}{e_p} + n \\ln \\frac{n}{e_n}\\right]',
  },
  { key: 'ripper-prune', name: 'RIPPER pruning value', tex: '\\frac{p - n}{p + n}' },
]

/**
 * The quality of a rule under a measure; larger is better. A rule covering nothing scores −∞ on every measure but
 * coverage and the likelihood ratio (both 0); FOIL gain is 0 for a rule covering negatives only and −∞ against a
 * parent without positives.
 */
export function ruleQuality(measure: RuleMeasure, counts: RuleCounts, options: RuleMeasureOptions = {}): number {
  const { p, n, P, N } = counts
  // Class counts for omai: the rule's class first, then the rest, padded to the class count.
  const k = Math.max(2, options.classes ?? 2)
  const covered = [p, n, ...new Array<number>(k - 2).fill(0)]
  const prior = [P, N, ...new Array<number>(k - 2).fill(0)]
  switch (measure) {
    case 'coverage':
      return P + N > 0 ? (p + n) / (P + N) : 0
    case 'precision':
    case 'laplace':
    case 'rule-accuracy':
    case 'wracc':
      return omaiRuleQuality(measure, covered, 0, prior)
    case 'm-estimate':
      return omaiRuleQuality('m-estimate', covered, 0, prior, options.m ?? 2)
    case 'foil-gain': {
      if (p === 0) return n > 0 ? 0 : -Infinity
      const parent = options.parent ?? { p: P, n: N }
      return parent.p > 0 ? foilGain(parent.p, parent.n, p, n, p) : -Infinity
    }
    case 'likelihood-ratio':
      return p + n > 0 && P + N > 0 ? likelihoodRatio([p, n], [P, N]) : 0
    case 'ripper-prune':
      return p + n > 0 ? (p - n) / (p + n) : -Infinity
  }
}
