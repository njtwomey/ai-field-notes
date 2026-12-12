/**
 * Toy reasoning traces for the process-reward and search figures. A problem is solved in a fixed number of steps; from
 * a correct prefix the generator writes a correct next step with probability q (the step accuracy), and a prefix with
 * an error stays wrong. A process reward model scores a prefix as N(separation, 1) when it looks correct and N(0, 1)
 * when it does not; a wrong step is a blind spot of the model, scored like a correct one from then on, with
 * probability `blindSpot`. Composed from omai-engine draws (`uniform`, `normal`, `keyFromPath`), the engine's
 * `rolloutValues` for Monte Carlo step labels and its `stepBeamSearch` for the search.
 */
import { foldIn, type Key, keyFromPath, normal, uniform } from 'omai-engine/random'
import { stepBeamSearch } from 'omai-engine/search'
import { rolloutValues } from 'omai-engine/stats'
import { toFlat, type Value } from 'omai-engine/tensor'

const draws = (t: Value): number[] => Array.from(toFlat(t), Number)

/** The chance that a trace finishes correct from a correct prefix with `left` steps to go, or from a wrong one. */
export function prefixValue(left: number, q: number, recovery: number, correct: boolean): number {
  if (!correct) return left === 0 ? 0 : recovery
  const clean = q ** left
  return clean + (1 - clean) * (left === 0 ? 0 : recovery)
}

/** Options of {@link stepValues}. */
export interface StepValueOptions {
  /** Steps in the solution. */
  readonly steps: number
  /** The chance that the generator's next step is correct, from a correct prefix. */
  readonly stepAccuracy: number
  /** The chance that a continuation of a wrong prefix still ends at the right answer. */
  readonly recovery: number
  /** The wrong step of the sampled trace (1-based), or 0 for a correct trace. */
  readonly wrongStep: number
  /** Rollouts per prefix. */
  readonly rollouts: number
  readonly seed: number
}

/** The labels of one sampled trace's prefixes 0 … steps (0 is the question alone). */
export interface StepValues {
  /** The true chance of finishing correct from each prefix. */
  readonly value: number[]
  /** The Monte Carlo estimate: the share of the rollouts from the prefix that reach the right answer. */
  readonly estimate: number[]
  /** The standard error of each estimate, from the estimate itself. */
  readonly standardError: number[]
  /** The hard label: 1 when any rollout reaches the right answer. */
  readonly hard: number[]
  /** The rollouts from each prefix that reached the right answer. */
  readonly successes: number[]
  /** Whether the sampled trace's own final answer is right: the label an outcome reward gives every step. */
  readonly outcome: number
}

/**
 * Monte Carlo step labels for one trace, as in Math-Shepherd: from each prefix, complete the solution `rollouts` times
 * and count how many completions reach the right answer (the engine's `rolloutValues`). The last prefix is the finished
 * trace, whose value is 0 or 1, so its label is exact.
 */
export function stepValues(options: StepValueOptions): StepValues {
  const { steps: D, stepAccuracy: q, recovery, wrongStep, rollouts: n, seed } = options
  const correctAfter = (t: number) => wrongStep === 0 || t < wrongStep
  const value = Array.from({ length: D + 1 }, (_, t) => prefixValue(D - t, q, recovery, correctAfter(t)))
  const labels = rolloutValues(
    value.map((v) => Math.min(1, Math.max(0, v))),
    n,
    keyFromPath(seed, 7),
  )
  return {
    value,
    estimate: draws(labels.estimate),
    standardError: draws(labels.standardError),
    hard: draws(labels.hard),
    successes: draws(labels.successes),
    outcome: correctAfter(D) ? 1 : 0,
  }
}

/** Options of {@link searchStudy}. */
export interface SearchOptions {
  /** Steps per solution. */
  readonly depth: number
  /** Candidates written from each kept prefix at each step. */
  readonly branching: number
  /** The mean step accuracy; each problem's own accuracy is spread ±0.15 around it. */
  readonly stepAccuracy: number
  /** The mean PRM score of a correct prefix, in units of the score noise. */
  readonly separation: number
  /** The chance that the reward model misses a wrong step and scores the prefix like a correct one from then on. */
  readonly blindSpot: number
  /** Distinct wrong final answers, for the vote. */
  readonly wrongAnswers: number
  /** Problems averaged over. */
  readonly problems: number
  /** Samples per step N: beam search keeps N / branching prefixes, best-of-N and the vote draw N whole traces. */
  readonly samples: readonly number[]
  readonly seed: number
}

/** One node of the example search tree. */
export interface TreeNode {
  readonly depth: number
  readonly score: number
  readonly correct: boolean
  /** Wrong, but scored like a correct prefix (a blind spot of the reward model). */
  readonly hidden: boolean
  readonly kept: boolean
  /** Index of the parent in the node list, −1 for children of the question. */
  readonly parent: number
}

/** Accuracy against compute for each method, and the example tree of problem 0 at each N. */
export interface SearchResult {
  readonly samples: number[]
  /** Steps generated per problem: N × depth for every method. */
  readonly steps: number[]
  readonly beam: number[]
  readonly bestOfN: number[]
  readonly vote: number[]
  /** The share of problems with at least one correct trace among N: the best any selector of whole traces can do. */
  readonly coverage: number[]
  /** The example tree of problem 0 for each N. */
  readonly trees: TreeNode[][]
  /** Whether beam search on problem 0 ended correct, for each N. */
  readonly treeCorrect: boolean[]
}

interface Rng {
  readonly u: number[]
  readonly z: number[]
  i: number
  j: number
}
const rngOf = (seed: number, parts: number[], size: number): Rng => ({
  u: draws(uniform(keyFromPath(seed, ...parts, 0), [size])),
  z: draws(normal(keyFromPath(seed, ...parts, 1), [size])),
  i: 0,
  j: 0,
})
const nextU = (r: Rng) => r.u[r.i++] ?? 0.5
const nextZ = (r: Rng) => r.z[r.j++] ?? 0

/** A prefix of a toy trace: whether it is correct, whether the reward model sees it as correct, and its score. */
interface Prefix {
  readonly correct: boolean
  readonly looks: boolean
  readonly score: number
}

/**
 * Step-level beam search (the engine's `stepBeamSearch`): keep the B = max(1, N / branching) prefixes with the highest
 * process reward; the first step writes B × N / B (N when B divides N) candidates from the question, and each later
 * step writes N / B children of every kept prefix. The answer is the top-scored finished trace.
 */
function beamSearch(N: number, o: SearchOptions, q: number, key: Key, record?: TreeNode[]): boolean {
  const width = Math.max(1, Math.floor(N / o.branching))
  const result = stepBeamSearch<Prefix>(
    { correct: true, looks: true, score: 0 },
    {
      expand: (node, count, k) => {
        const u = draws(uniform(foldIn(k, 0), [count]))
        const miss = draws(uniform(foldIn(k, 1), [count]))
        const z = draws(normal(foldIn(k, 2), [count]))
        return u.map((ui, c) => {
          const correct = node.correct && ui < q
          // A new error is missed with probability blindSpot; an old one stays missed or seen.
          const looks = correct || (node.correct ? (miss[c] ?? 1) < o.blindSpot : node.looks)
          return { correct, looks, score: (looks ? o.separation : 0) + (z[c] ?? 0) }
        })
      },
      score: (node) => node.score,
      width,
      branching: Math.max(1, Math.floor(N / width)),
      depth: o.depth,
      record: record !== undefined,
      key,
    },
  )
  if (record)
    for (const node of result.tree ?? [])
      record.push({
        depth: node.depth,
        score: node.score,
        correct: node.state.correct,
        hidden: !node.state.correct && node.state.looks,
        kept: node.kept,
        parent: node.parent,
      })
  return result.best.correct
}

/** N whole traces: whether the top-scored one is correct, whether any is, and whether the plurality answer is right. */
function wholeTraces(N: number, o: SearchOptions, q: number, rng: Rng): { best: boolean; any: boolean; vote: boolean } {
  const pTrace = q ** o.depth
  let bestScore = -Infinity
  let best = false
  let any = false
  const counts = new Array<number>(o.wrongAnswers + 1).fill(0)
  for (let i = 0; i < N; i++) {
    const correct = nextU(rng) < pTrace
    const looks = correct || nextU(rng) < o.blindSpot
    const score = (looks ? o.separation : 0) + nextZ(rng)
    if (score > bestScore) {
      bestScore = score
      best = correct
    }
    any ||= correct
    const answer = correct ? 0 : 1 + Math.min(o.wrongAnswers - 1, Math.floor(nextU(rng) * o.wrongAnswers))
    counts[answer]++
  }
  const top = Math.max(...counts)
  const tied = counts.filter((c) => c === top).length
  const vote = counts[0] === top && nextU(rng) < 1 / tied
  return { best, any, vote }
}

/** Accuracy against steps generated for step-level beam search, best-of-N, the majority vote and coverage. */
export function searchStudy(o: SearchOptions, progress: (fraction: number) => void = () => {}): SearchResult {
  const P = o.problems
  const qs = draws(uniform(keyFromPath(o.seed, 3), [P])).map((u) =>
    Math.min(0.99, Math.max(0.05, o.stepAccuracy + 0.3 * (u - 0.5))),
  )
  const beam: number[] = []
  const bestOfN: number[] = []
  const vote: number[] = []
  const coverage: number[] = []
  const trees: TreeNode[][] = []
  const treeCorrect: boolean[] = []
  o.samples.forEach((N, k) => {
    let b = 0
    let bo = 0
    let v = 0
    let cv = 0
    for (let p = 0; p < P; p++) {
      const record: TreeNode[] | undefined = p === 0 ? [] : undefined
      const ok = beamSearch(N, o, qs[p], keyFromPath(o.seed, 1, k, p), record)
      if (ok) b++
      if (record) {
        trees.push(record)
        treeCorrect.push(ok)
      }
      const whole = wholeTraces(N, o, qs[p], rngOf(o.seed, [2, k, p], 4 * N + 4))
      if (whole.best) bo++
      if (whole.any) cv++
      if (whole.vote) v++
    }
    beam.push(b / P)
    bestOfN.push(bo / P)
    vote.push(v / P)
    coverage.push(cv / P)
    progress((k + 1) / o.samples.length)
  })
  return {
    samples: [...o.samples],
    steps: o.samples.map((N) => N * o.depth),
    beam,
    bestOfN,
    vote,
    coverage,
    trees,
    treeCorrect,
  }
}
