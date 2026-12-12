/**
 * Bayesian rule lists (Letham, Rudin, McCormick and Madigan 2015, §2.2 to §2.6) as the note derives them: the log
 * posterior of a decision list over pre-mined antecedents, and a Metropolis-Hastings chain over lists recorded state by
 * state. The prior: the length is Poisson(λ) truncated to 0 … |A|; each antecedent's cardinality is Poisson(η)
 * truncated to the cardinalities that still have unused antecedents; the antecedent is uniform among the unused ones of
 * that cardinality. Each rule's class distribution has a Dirichlet(α) prior, integrated out (a Dirichlet-multinomial
 * marginal likelihood). Proposals, chosen uniformly among those possible: move one antecedent, add an unused one at a
 * position, or remove one, with the Hastings correction. Log-gamma values are omai `lgamma`; each step draws four omai
 * `uniform`s from its own key.
 *
 * Stands in for a missing engine function (OMAI_ENGINE_GAPS.md ST-2): omai `bayesianRuleListAlgorithm` mines its own
 * antecedents, uses a simpler prior (a fixed normaliser over all cardinalities and the count of all antecedents of a
 * size, not the unused ones) and add / remove / swap proposals, and `ruleListLogPosterior` returns the total only (wanted:
 * `ruleListPosterior(data, list, options)` with `logPrior`, `logLikelihood`, `counts`, `probabilities`, Letham's
 * prior and the move / add / remove proposals, over a given antecedent set).
 */
import { lgamma } from 'omai-engine/numerics/special'
import { foldIn, type Key, uniform } from 'omai-engine/random'
import { item, toFlat } from 'omai-engine/tensor'
import type { Antecedent } from './rule-conditions'

/** The prior's mean length λ (default 3), mean cardinality η (default 1) and Dirichlet pseudo-count α (default 1). */
export type BrlPrior = { lambda?: number; eta?: number; alpha?: number }

/** A list's log prior, log marginal likelihood, their sum, and the class counts each rule captures (default last). */
export type BrlScore = { logPrior: number; logLikelihood: number; logPosterior: number; counts: number[][] }

const LG = new Map<number, number>()
/** `ln Γ(x)` (omai `lgamma`), cached: the chain asks for the same small arguments thousands of times. */
function logGamma(x: number): number {
  let v = LG.get(x)
  if (v === undefined) {
    v = item(lgamma(x))
    LG.set(x, v)
  }
  return v
}
const logFactorial = (k: number) => logGamma(k + 1)

/** The class counts each rule of a list captures (a row goes to the first antecedent it meets), the default last. */
export function capturedCounts(
  list: readonly number[],
  antecedents: readonly Antecedent[],
  y: ArrayLike<number>,
  classes: number,
): number[][] {
  const counts = Array.from({ length: list.length + 1 }, () => new Array<number>(classes).fill(0))
  for (let i = 0; i < y.length; i++) {
    let k = list.findIndex((j) => antecedents[j].mask[i])
    if (k < 0) k = list.length
    counts[k][y[i]]++
  }
  return counts
}

/** The unnormalised log posterior of a decision list (see the module comment). */
export function ruleListLogPosterior(
  list: readonly number[],
  antecedents: readonly Antecedent[],
  y: ArrayLike<number>,
  classes: number,
  prior: BrlPrior = {},
): BrlScore {
  const lambda = prior.lambda ?? 3
  const eta = prior.eta ?? 1
  const alpha = prior.alpha ?? 1
  const A = antecedents.length
  // Length: Poisson(λ) truncated to 0 … A.
  let norm = 0
  for (let k = 0; k <= A; k++) norm += Math.exp(k * Math.log(lambda) - logFactorial(k))
  let logPrior = list.length * Math.log(lambda) - logFactorial(list.length) - Math.log(norm)
  // Cardinalities among those with unused antecedents, then a uniform unused antecedent, in order.
  const sizes = antecedents.map((a) => a.conditions.length)
  const remaining = new Map<number, number>()
  for (const c of sizes) remaining.set(c, (remaining.get(c) ?? 0) + 1)
  for (const j of list) {
    const c = sizes[j]
    let z = 0
    for (const [size, count] of remaining) if (count > 0) z += Math.exp(size * Math.log(eta) - logFactorial(size))
    logPrior += c * Math.log(eta) - logFactorial(c) - Math.log(z)
    logPrior -= Math.log(remaining.get(c) ?? 1)
    remaining.set(c, (remaining.get(c) ?? 1) - 1)
  }
  // Dirichlet-multinomial marginal likelihood per rule.
  const counts = capturedCounts(list, antecedents, y, classes)
  const constant = logGamma(classes * alpha) - classes * logGamma(alpha)
  let logLikelihood = 0
  for (const c of counts) {
    let total = 0
    let term = constant
    for (let l = 0; l < classes; l++) {
      term += logGamma(c[l] + alpha)
      total += c[l] + alpha
    }
    logLikelihood += term - logGamma(total)
  }
  return { logPrior, logLikelihood, logPosterior: logPrior + logLikelihood, counts }
}

/** The posterior mean class probabilities of each rule, `(α + N_jl) / Σ_k (α + N_jk)`, the default last. */
export function ruleProbabilities(counts: readonly number[][], alpha = 1): number[][] {
  return counts.map((c) => {
    const total = c.reduce((a, b) => a + b + alpha, 0)
    return c.map((v) => (v + alpha) / total)
  })
}

/** One state of the chain: the list after step `t`, the proposal, whether it was accepted, and the best list so far. */
export type BrlStep = {
  t: number
  list: number[]
  logPosterior: number
  proposal: 'start' | 'move' | 'add' | 'remove'
  proposed: number[]
  proposedLogPosterior: number
  accepted: boolean
  best: number[]
  bestLogPosterior: number
}

/** The Metropolis-Hastings chain over decision lists from the empty list (or `start`): `steps + 1` states. */
export function bayesianRuleListTrace(
  antecedents: readonly Antecedent[],
  y: ArrayLike<number>,
  classes: number,
  key: Key,
  options: BrlPrior & { steps?: number; start?: number[] } = {},
): BrlStep[] {
  const A = antecedents.length
  const score = (l: number[]) => ruleListLogPosterior(l, antecedents, y, classes, options).logPosterior
  let list = (options.start ?? []).slice()
  let lp = score(list)
  let best = list.slice()
  let bestLp = lp
  const out: BrlStep[] = [
    {
      t: 0,
      list,
      logPosterior: lp,
      proposal: 'start',
      proposed: list,
      proposedLogPosterior: lp,
      accepted: true,
      best,
      bestLogPosterior: bestLp,
    },
  ]
  const kinds = (l: number[]) => {
    const k: ('move' | 'add' | 'remove')[] = []
    if (l.length >= 2) k.push('move')
    if (l.length < A) k.push('add')
    if (l.length >= 1) k.push('remove')
    return k
  }
  const steps = options.steps ?? 2000
  for (let t = 1; t <= steps; t++) {
    // Four draws per step: the kind, two positions or choices, and the acceptance.
    const u = toFlat(uniform(foldIn(key, t), [4]))
    const pick = (k: number, size: number) => Math.min(size - 1, Math.floor(u[k] * size))
    const possible = kinds(list)
    const kind = possible[pick(0, possible.length)]
    const proposed = list.slice()
    let logQForward = -Math.log(possible.length)
    let logQBack = 0
    const m = list.length
    if (kind === 'move') {
      const from = pick(1, m)
      let to = pick(2, m - 1)
      if (to >= from) to++
      const [a] = proposed.splice(from, 1)
      proposed.splice(to, 0, a)
      logQForward += -Math.log(m * (m - 1))
      logQBack = -Math.log(kinds(proposed).length) - Math.log(m * (m - 1))
    } else if (kind === 'add') {
      const unused = Array.from({ length: A }, (_, j) => j).filter((j) => !list.includes(j))
      proposed.splice(pick(2, m + 1), 0, unused[pick(1, unused.length)])
      logQForward += -Math.log((A - m) * (m + 1))
      logQBack = -Math.log(kinds(proposed).length) - Math.log(m + 1)
    } else {
      proposed.splice(pick(1, m), 1)
      logQForward += -Math.log(m)
      logQBack = -Math.log(kinds(proposed).length) - Math.log((A - (m - 1)) * m)
    }
    const plp = score(proposed)
    const accepted = Math.log(u[3]) < plp - lp + logQBack - logQForward
    if (accepted) {
      list = proposed
      lp = plp
      if (lp > bestLp) {
        best = list.slice()
        bestLp = lp
      }
    }
    out.push({
      t,
      list,
      logPosterior: lp,
      proposal: kind,
      proposed,
      proposedLogPosterior: plp,
      accepted,
      best,
      bestLogPosterior: bestLp,
    })
  }
  return out
}
