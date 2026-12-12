/**
 * Simulated labelling functions for the programmatic weak supervision notes (a fixed accuracy ladder with one copied
 * function, prompted labellers with two dependent prompts, and the engine's `labellingFunctions` generator), with the
 * engine's label model and majority vote applied to them.
 */
import { generate } from 'omai-engine/data'
import { labellingFunctions } from 'omai-engine/datasets'
import { labellingMatrixSummary, labelModel, majorityVote } from 'omai-engine/learn'
import { logit } from 'omai-engine/numerics/special'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item, toArray, toFlat } from 'omai-engine/tensor'

const N = 3000

/** Accuracies spaced evenly from 0.55 up to the best labelling function's accuracy. */
const accuracies = (m: number, best: number) =>
  Array.from({ length: m }, (_, i) => (m === 1 ? best : 0.55 + ((best - 0.55) * i) / (m - 1))).reverse()

/**
 * Simulates labelling functions on balanced binary points: votes are class 0 or 1, or −1 for an abstention. Each covers
 * a point with probability `coverage` and, when it does, is right with its accuracy. With probability ρ, LF 2 copies
 * LF 1's vote wherever LF 1 votes, which breaks conditional independence.
 */
export function simulateVotes(m: number, best: number, coverage: number, rho: number, seed: number) {
  const g = new Generator(keyFromPath(0, seed))
  const acc = accuracies(m, best)
  const y: number[] = []
  const votes: number[][] = []
  for (let i = 0; i < N; i++) {
    const yi = item(g.uniform([])) < 0.5 ? 1 : 0
    const row = acc.map((a) => (item(g.uniform([])) < coverage ? (item(g.uniform([])) < a ? yi : 1 - yi) : -1))
    if (m > 1 && row[0] !== -1 && item(g.uniform([])) < rho) row[1] = row[0]
    y.push(yi)
    votes.push(row)
  }
  return { y, votes }
}

/** The share of items whose label matches the truth; an item left at −1 (a tie or no votes) counts one half. */
const accuracyOf = (labels: readonly number[], truth: readonly number[]) =>
  truth.reduce((s, y, i) => s + (labels[i] < 0 ? 0.5 : labels[i] === y ? 1 : 0), 0) / truth.length

/** The log-odds of each accuracy, the weight of its vote. */
const logOdds = (accuracies: readonly number[]) => Array.from(toFlat(logit([...accuracies])))
/** Estimated accuracies are kept in [0.5, 0.99], so every log-odds weight is finite and non-negative. */
const clampAccuracy = (a: number) => Math.min(0.99, Math.max(0.5, a))

/**
 * The label model's accuracy estimates from agreements alone (triplet start, then the matrix-completion fit), against
 * each function's realised accuracy on the points it votes on; and the accuracy of majority vote and of votes weighted
 * by the log-odds of the estimated and of the realised accuracies.
 */
export function labelModelStudy(m: number, best: number, coverage: number, rho: number, seed: number) {
  const { y, votes } = simulateVotes(m, best, coverage, rho, seed)
  const classes = [0, 1]
  // Realised accuracy of each LF on the points it votes on; copying changes LF 2's accuracy towards LF 1's.
  const realised = (labellingMatrixSummary(votes, { classes, truth: y }).accuracy ?? []).map((a) =>
    Number.isFinite(a) ? a : 0.5,
  )
  const est = labelModel({ classes }).fit({ x: votes }).accuracies.map(clampAccuracy)
  const vote = (weights: number[]) => accuracyOf(majorityVote(votes, { classes, weights }).labels, y)
  return {
    acc: realised,
    est,
    mv: vote(new Array<number>(m).fill(1)),
    lm: vote(logOdds(est)),
    oracle: vote(logOdds(realised)),
    err: est.reduce((s, a, i) => s + Math.abs(a - realised[i]), 0) / m,
  }
}

/** One simulated labeller: the chance it votes on an item, and the chance its vote is right when it does. */
export interface Labeller {
  readonly accuracy: number
  readonly coverage: number
}

/** The ρ values of the sweep in {@link promptSweep}. */
export const RHO_GRID = Array.from({ length: 11 }, (_, i) => i / 10)

/**
 * The labellers of the language-model labelling figure on n balanced binary items: two prompts to one language model
 * (labellers 0 and 1), a second language model (2) and a keyword rule (3). Prompt 2 repeats prompt 1's vote with
 * probability ρ, so the two share errors beyond what the true label explains. The uniforms are drawn once, so votes at
 * different ρ differ only through the copying.
 */
export function promptLabellers(labellers: readonly Labeller[], n: number, seed: number) {
  const g = new Generator(keyFromPath(1, seed))
  const m = labellers.length
  const uy = toFlat(g.uniform([n]))
  const uv = toFlat(g.uniform([n, m, 2]))
  const uc = toFlat(g.uniform([n]))
  const y = Array.from(uy, (u) => (u < 0.5 ? 1 : 0))
  const votesAt = (rho: number) =>
    y.map((yi, i) => {
      const row = labellers.map((l, j) => {
        const k = 2 * (i * m + j)
        return uv[k] < l.coverage ? (uv[k + 1] < l.accuracy ? yi : 1 - yi) : -1
      })
      if (uc[i] < rho) row[1] = row[0]
      return row
    })
  return { y, votesAt }
}

type PromptLabellers = ReturnType<typeof promptLabellers>

/** The label of each item under a posterior `[n][2]`; −1 on an exact tie. */
const decide = (post: readonly (readonly number[])[]) => post.map((p) => (p[1] > p[0] ? 1 : p[1] < p[0] ? 0 : -1))

/**
 * At one ρ: the accuracy of majority vote, of the label model, of the label model told that the two prompts are
 * dependent (`ignore`), and of prompt 1 alone; the two label models' estimated accuracies and every labeller's realised
 * accuracy.
 */
export function promptAt(sim: PromptLabellers, rho: number) {
  const { y } = sim
  const votes = sim.votesAt(rho)
  const classes = [0, 1]
  const free = labelModel({ classes }).fit({ x: votes })
  const told = labelModel({ classes, ignore: [[0, 1]] }).fit({ x: votes })
  const realised = (labellingMatrixSummary(votes, { classes, truth: y }).accuracy ?? []).map((a) =>
    Number.isFinite(a) ? a : 0.5,
  )
  return {
    majority: accuracyOf(majorityVote(votes, { classes }).labels, y),
    labelModel: accuracyOf(decide(free.posterior), y),
    declared: accuracyOf(decide(told.posterior), y),
    single: accuracyOf(
      votes.map((row) => row[0]),
      y,
    ),
    estimated: [...free.accuracies],
    estimatedDeclared: [...told.accuracies],
    realised,
  }
}

/** {@link promptAt} over {@link RHO_GRID}: the four accuracies at every ρ. */
export function promptSweep(sim: PromptLabellers) {
  return RHO_GRID.map((rho) => {
    const s = promptAt(sim, rho)
    return { majority: s.majority, labelModel: s.labelModel, declared: s.declared, single: s.single }
  })
}

/** The knobs of {@link agreementStudy}, passed to the engine's `labellingFunctions` generator. */
export interface AgreementOptions {
  readonly functions: number
  readonly duplicates: number
  readonly minAccuracy: number
  readonly maxAccuracy: number
  readonly seed: number
}

/**
 * The agreement identity of data programming on the engine's `labellingFunctions` data (2000 balanced binary items,
 * coverages uniform on [0.2, 0.8]): for every pair of functions, the observed mean of λᵢλⱼ (votes on the ±1 scale,
 * abstentions 0) against the product aᵢaⱼ that conditional independence predicts, with aᵢ = βᵢ(2αᵢ − 1) from the true
 * coverage βᵢ and accuracy αᵢ. Copies of the first function share its coverage and accuracy. Also the accuracy of
 * majority vote, of the label model and of the exact posterior, and the label model's estimated accuracies.
 */
export function agreementStudy(o: AgreementOptions) {
  const n = 2000
  const generated = generate(labellingFunctions, {
    knobs: {
      n,
      classes: 2,
      functions: o.functions,
      duplicates: o.duplicates,
      minAccuracy: o.minAccuracy,
      maxAccuracy: o.maxAccuracy,
      minCoverage: 0.2,
      maxCoverage: 0.8,
    },
    key: keyFromPath(5, o.seed),
  })
  const votes = toArray(generated.data.x) as number[][]
  const y = Array.from(toFlat(generated.data.y))
  const extra = generated.truth.extra as unknown as {
    accuracy: number[]
    coverage: number[]
    posterior: (row: readonly number[]) => ArrayLike<number>
  }
  const width = o.functions + o.duplicates
  const source = (j: number) => (j < o.functions ? j : 0)
  const accuracy = Array.from({ length: width }, (_, j) => extra.accuracy[source(j)])
  const a = Array.from({ length: width }, (_, j) => extra.coverage[source(j)] * (2 * accuracy[j] - 1))
  const signed = votes.map((row) => row.map((v) => (v < 0 ? 0 : 2 * v - 1)))
  const pairs: { i: number; j: number; predicted: number; observed: number; copy: boolean }[] = []
  for (let i = 0; i < width; i++)
    for (let j = i + 1; j < width; j++) {
      const observed = signed.reduce((s, row) => s + row[i] * row[j], 0) / n
      pairs.push({ i, j, predicted: a[i] * a[j], observed, copy: source(i) === source(j) })
    }
  const classes = [0, 1]
  const lm = labelModel({ classes }).fit({ x: votes })
  const exact = votes.map((row) => {
    const p = extra.posterior(row)
    return p[1] > p[0] ? 1 : p[1] < p[0] ? 0 : -1
  })
  return {
    pairs,
    accuracy,
    estimated: [...lm.accuracies],
    majority: accuracyOf(majorityVote(votes, { classes }).labels, y),
    labelModel: accuracyOf(decide(lm.posterior), y),
    posterior: accuracyOf(exact, y),
  }
}
