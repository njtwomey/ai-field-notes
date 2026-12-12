/**
 * The simple model of the multi-agent note. Two kinds of task meet two kinds of team.
 *
 * - A depth task has one right answer. n agents answer it independently and vote. With probability `correlation` all
 *   agents share one answer (a common error mode, such as the same misconception); otherwise their answers are
 *   independent draws, right with probability p, and the majority wins (ties split evenly).
 * - A breadth task has M subtopics, and one agent's context holds `capacity` of them. An orchestrator hands the
 *   subtopics to n workers; each worker covers at most `capacity`, gets each one right with probability q, and its
 *   result is lost or garbled in the handoff with probability `handoff`. A single agent (n = 1) has no handoff.
 *
 * Costs are in units of one agent's full run; the orchestrated team also pays `overhead` per worker (the task
 * message, the returned summary and the orchestrator reading it). Majority votes use the engine's binomial.
 */
import { binomial } from 'omai-engine/dists'
import { toFlat } from 'omai-engine/tensor'

/** Settings of the model. */
export interface TeamModel {
  /** One agent's accuracy on the depth task, in [0, 1]. */
  readonly p: number
  /** Probability that all voters share one answer, in [0, 1]. */
  readonly correlation: number
  /** Subtopics of the breadth task. */
  readonly subtopics: number
  /** Subtopics one agent's context holds. */
  readonly capacity: number
  /** Accuracy on a covered subtopic, in [0, 1]. */
  readonly q: number
  /** Probability that a worker's result is lost in the handoff, in [0, 1]. */
  readonly handoff: number
  /** Extra cost per worker, in agent runs. */
  readonly overhead: number
}

/** Probability that the right answer wins a majority vote of n independent answers, each right with probability p. */
export function majorityAccuracy(n: number, p: number): number {
  const ks = Array.from({ length: n + 1 }, (_, k) => k)
  const pmf = toFlat(binomial(n, p).prob(ks)) as number[]
  let total = 0
  for (const k of ks) {
    const w = pmf[k] ?? 0
    if (2 * k > n) total += w
    else if (2 * k === n) total += w / 2
  }
  return total
}

/** Accuracy and cost of a team of n agents on each kind of task. */
export interface TeamPoint {
  readonly votingAccuracy: number
  readonly votingCost: number
  readonly orchestratedAccuracy: number
  readonly orchestratedCost: number
  /** Share of the breadth task's subtopics the team covers. */
  readonly coverage: number
}

/** The model's figures for a team of n agents (n a positive integer). */
export function teamPoint(n: number, m: TeamModel): TeamPoint {
  const votingAccuracy = m.correlation * m.p + (1 - m.correlation) * majorityAccuracy(n, m.p)
  const covered = Math.min(m.subtopics, n * m.capacity)
  const coverage = covered / m.subtopics
  const delivered = n === 1 ? 1 : 1 - m.handoff
  return {
    votingAccuracy,
    votingCost: n,
    orchestratedAccuracy: m.q * coverage * delivered,
    orchestratedCost: covered / m.capacity + (n === 1 ? 0 : m.overhead * n),
    coverage,
  }
}

/** The model over teams of 1 … nMax agents. */
export function teamCurves(nMax: number, m: TeamModel): { n: number[]; points: TeamPoint[] } {
  const n = Array.from({ length: nMax }, (_, i) => i + 1)
  return { n, points: n.map((k) => teamPoint(k, m)) }
}
