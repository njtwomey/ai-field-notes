/**
 * Crowds of annotators for the crowdsourcing notes, drawn by omai-engine's `crowdLabels` generator and aggregated by
 * its `majorityVote` and `dawidSkene`. `mace` stands in for a missing engine aggregator (OMAI_ENGINE_GAPS.md,
 * crowdsourcing-1).
 */
import { generate } from 'omai-engine/data'
import { crowdLabels } from 'omai-engine/datasets'
import { dawidSkene, majorityVote } from 'omai-engine/learn'
import { keyFromPath } from 'omai-engine/random'
import { toFlat } from 'omai-engine/tensor'

/** The knobs of the engine's `crowdLabels` generator. */
export interface CrowdKnobs {
  readonly items: number
  readonly workers: number
  /** How many distinct workers label each item. */
  readonly perItem: number
  readonly classes: number
  /** Dirichlet concentration on the diagonal of an honest worker's confusion rows: row c is Dirichlet(1, …, 1 + skill, …, 1). */
  readonly skill: number
  /** Share of workers who answer uniformly at random (the first workers). */
  readonly spammers: number
  /** Share of workers who answer the next class round, (y + 1) mod K, with their skill (after the spammers). */
  readonly adversaries: number
}

/** One crowd: the votes matrix and the truth the generator made it from. */
export interface Crowd {
  /** Votes `[items][workers]`, -1 where a worker did not label the item. */
  readonly votes: number[][]
  /** The hidden true class of every item. */
  readonly truth: number[]
  /** Every worker's confusion matrix `[worker][true][given]`. */
  readonly confusion: number[][][]
  /** `spammer`, `adversary` or `honest` for every worker. */
  readonly kinds: string[]
  /** The Bayes label of every item: the most probable class under the true confusion matrices. */
  readonly oracle: number[]
}

/** Draws a crowd from `crowdLabels` with the key `keyFromPath(seed, stream)`. */
export function drawCrowd(knobs: CrowdKnobs, seed: number, stream = 0): Crowd {
  const g = generate(crowdLabels, { knobs: { ...knobs }, key: keyFromPath(seed, stream) })
  const d = g.data
  const users = toFlat(d.users)
  const items = toFlat(d.items)
  const values = toFlat(d.values)
  const votes = Array.from({ length: d.nItems }, () => new Array<number>(d.nUsers).fill(-1))
  for (let r = 0; r < users.length; r++) votes[items[r]][users[r]] = values[r]
  const truth = (g.truth.latents?.['trueLabels'] ?? []) as number[]
  const extra = g.truth.extra ?? {}
  const confusion = extra['confusion'] as number[][][]
  const kinds = extra['workerKinds'] as string[]
  const posterior = extra['posterior'] as (answers: { worker: number; label: number }[]) => ArrayLike<number>
  const oracle = votes.map((row) => {
    const answers = row.flatMap((label, worker) => (label < 0 ? [] : [{ worker, label }]))
    return argmax(Array.from(posterior(answers)))
  })
  return { votes, truth, confusion, kinds, oracle }
}

/** Index of the largest entry; the first on ties. */
export function argmax(xs: ArrayLike<number>): number {
  let best = 0
  for (let i = 1; i < xs.length; i++) if (xs[i] > xs[best]) best = i
  return best
}

/** Share of items whose label matches the truth. */
export function accuracy(truth: readonly number[], labels: readonly number[]): number {
  return truth.reduce((s, y, i) => s + (labels[i] === y ? 1 : 0), 0) / truth.length
}

export interface CrowdStudy {
  /** True accuracy of each annotator: the mean of the two diagonal entries of its confusion matrix. */
  readonly acc: number[]
  /** Accuracy estimated by Dawid–Skene: the mean of the two diagonal entries of its fitted confusion matrix. */
  readonly est: number[]
  /** Accuracy of majority vote (a tie scores one half) and of Dawid–Skene against the truth. */
  readonly mv: number
  readonly ds: number
  /** The first `spammers` annotators answer at random. */
  readonly spammers: number
}

const STUDY_ITEMS = 300
const STUDY_SKILL = 3
const STUDY_ITERATIONS = 50

/**
 * The study of the DawidSkeneEm figure: 300 binary items, each labelled by every annotator. A share of the annotators
 * are spammers who answer at random; each confusion row of the others is Dirichlet(4, 1) on (right, wrong), so an honest
 * annotator is right with probability 0.8 on average. Dawid–Skene runs 50 EM steps from the majority-vote shares, with
 * a pseudo-count of 10⁻³ on every confusion count against log 0.
 */
export function crowdStudy(annotators: number, spam: number, seed: number): CrowdStudy {
  const m = annotators
  const crowd = drawCrowd(
    { items: STUDY_ITEMS, workers: m, perItem: m, classes: 2, skill: STUDY_SKILL, spammers: spam, adversaries: 0 },
    seed,
  )
  const { votes, truth, confusion, kinds } = crowd
  const classes = [0, 1]
  const fit = dawidSkene({ mode: 'full', classes, smoothing: 1e-3, maxIter: STUDY_ITERATIONS, tol: 0 }).fit({
    x: votes,
  })
  const vote = majorityVote(votes, { classes }).labels
  // Ties in majority vote are broken by a fair coin, so each tie scores one half.
  const mv = truth.reduce((t, y, i) => t + (vote[i] < 0 ? 0.5 : vote[i] === y ? 1 : 0), 0) / truth.length
  const ds = accuracy(truth, fit.labels)
  const acc = confusion.map((c) => (c[0][0] + c[1][1]) / 2)
  const est = fit.confusions.map((c) => (c[0][0] + c[1][1]) / 2)
  return { acc, est, mv, ds, spammers: kinds.filter((k) => k === 'spammer').length }
}

/** A fitted MACE model. */
export interface MaceFit {
  /** The most probable true class of every item. */
  readonly labels: number[]
  /** The posterior over every item's true class `[items][classes]`. */
  readonly posterior: number[][]
  /** θ_j: the probability that worker j copies the true label rather than spamming. */
  readonly trust: number[]
  /** ξ_j: worker j's distribution over the labels it gives when it spams `[workers][classes]`. */
  readonly strategy: number[][]
  readonly iterations: number
}

/**
 * MACE (Hovy et al. 2013) by EM: worker j either copies the true label, with probability θ_j, or spams, drawing a
 * label from its own strategy ξ_j, so P(vote a | true t) = θ_j [a = t] + (1 − θ_j) ξ_ja. The true labels have a
 * uniform prior. Each step computes the posterior of every item's class and, for every vote, the posterior that it was
 * spam, then sets θ_j and ξ_j to their expected counts with a pseudo-count `smoothing` on each (a MAP estimate under
 * Beta and Dirichlet priors). Starts from the majority-vote shares of the engine's `majorityVote`.
 *
 * Stands in for a missing engine aggregator (OMAI_ENGINE_GAPS.md, crowdsourcing-1: `dawidSkene` mode `mace`).
 */
export function mace(
  votes: number[][],
  classes: number,
  options: { readonly maxIter?: number; readonly smoothing?: number } = {},
): MaceFit {
  const maxIter = options.maxIter ?? 50
  const s = options.smoothing ?? 0.5
  const k = classes
  const n = votes.length
  const m = votes[0]?.length ?? 0
  const cls = Array.from({ length: k }, (_, c) => c)
  let posterior = majorityVote(votes, { classes: cls }).proba.map((row) => [...row])
  let trust = new Array<number>(m).fill(0.5)
  let strategy = Array.from({ length: m }, () => new Array<number>(k).fill(1 / k))
  let iterations = 0
  for (let it = 0; it < maxIter; it++) {
    // M-step from the current posterior and parameters: expected copies and spam labels per worker.
    const copied = new Array<number>(m).fill(0)
    const total = new Array<number>(m).fill(0)
    const spamCounts = Array.from({ length: m }, () => new Array<number>(k).fill(0))
    for (let i = 0; i < n; i++)
      for (let j = 0; j < m; j++) {
        const a = votes[i][j]
        if (a < 0) continue
        const pa = posterior[i][a]
        const th = trust[j]
        const spamA = (1 - th) * strategy[j][a]
        const copy = (pa * th) / (th + spamA)
        copied[j] += copy
        total[j] += 1
        spamCounts[j][a] += 1 - copy
      }
    trust = copied.map((c, j) => (c + s) / (total[j] + 2 * s))
    strategy = spamCounts.map((row) => {
      const z = row.reduce((u, v) => u + v, 0) + k * s
      return row.map((v) => (v + s) / z)
    })
    // E-step: the posterior of every item's class under the new parameters.
    posterior = votes.map((row) => {
      const lp = new Array<number>(k).fill(0)
      row.forEach((a, j) => {
        if (a < 0) return
        const spamA = (1 - trust[j]) * strategy[j][a]
        for (let t = 0; t < k; t++) lp[t] += Math.log((t === a ? trust[j] : 0) + spamA)
      })
      const top = Math.max(...lp)
      const e = lp.map((v) => Math.exp(v - top))
      const z = e.reduce((u, v) => u + v, 0)
      return e.map((v) => v / z)
    })
    iterations = it + 1
  }
  return { labels: posterior.map((p) => argmax(p)), posterior, trust, strategy, iterations }
}
