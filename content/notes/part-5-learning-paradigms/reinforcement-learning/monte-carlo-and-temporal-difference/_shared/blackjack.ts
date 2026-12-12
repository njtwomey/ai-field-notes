/**
 * Monte Carlo on blackjack (Sutton and Barto, Examples 5.1 and 5.3), composed from omai: the gymnasium-style
 * `blackjack` environment; first-visit Monte Carlo prediction of the policy that sticks on 20 or 21
 * (`offPolicyMonteCarloPrediction` with the target equal to the behaviour, so every importance ratio is 1 and the
 * estimate is the plain average of the returns); and Monte Carlo control with exploring starts (`monteCarloControl`,
 * sample-average updates, greedy after a uniformly random first action). Episodes are run by the engine's training loop
 * (`trainingAlgorithm`, stepped with `iterate`), which keeps a snapshot of the estimates whenever the episode count
 * reaches one of the snapshot counts.
 */
import { monteCarloControl, offPolicyMonteCarloPrediction } from 'omai-engine/agents'
import { blackjack, type BlackjackObservation } from 'omai-engine/environments'
import { keyFromPath } from 'omai-engine/random'
import { type Agent, trainingAlgorithm } from 'omai-engine/rl'
import { iterate } from 'omai-engine/trace'

export type BlackjackMode = 'evaluate' | 'control'

/** Player sums 12 to 21 (rows) and the dealer's showing card, ace (1) to 10 (columns). */
export const SUMS = Array.from({ length: 10 }, (_, i) => 12 + i)
export const DEALER = Array.from({ length: 10 }, (_, i) => 1 + i)

/** The estimates after some number of episodes, as 10 × 10 grids `[row = sum − 12][column = card − 1]`. */
export type BlackjackFrame = {
  readonly episodes: number
  /** State values with no usable ace and with one. */
  readonly values: readonly [number[][], number[][]]
  /** 1 where the greedy action hits, 0 where it sticks, NaN where no action has been tried (control only). */
  readonly hit: readonly [number[][], number[][]]
}

export type BlackjackInput = {
  readonly mode: BlackjackMode
  readonly episodes: number
  readonly seed: number
  /** The number of snapshots, spaced geometrically from the first episode to the last. */
  readonly frames: number
}

/** The policy evaluated in the prediction mode: stick on 20 or 21, otherwise hit. */
const stickOn20 = (o: BlackjackObservation): number[] => (o[0] >= 20 ? [1, 0] : [0, 1])

/** The table row of an observation (the engine's mixed-radix code of player sum, dealer card and usable ace). */
const code = (sum: number, card: number, ace: number) => (sum * 11 + card) * 2 + ace

/** The episode counts at which to keep a snapshot: 0, then geometrically spaced up to `episodes`. */
export function snapshotCounts(episodes: number, frames: number): number[] {
  const out = new Set<number>([0])
  for (let i = 0; i < frames; i++) out.add(Math.round(episodes ** (i / Math.max(frames - 1, 1))))
  out.add(episodes)
  return [...out].sort((a, b) => a - b)
}

function grids(read: (sum: number, card: number, ace: number) => number): [number[][], number[][]] {
  const grid = (ace: number) => SUMS.map((sum) => DEALER.map((card) => read(sum, card, ace)))
  return [grid(0), grid(1)]
}

/** Run Monte Carlo prediction or control on blackjack and keep snapshots of its estimates. */
export function blackjackStudy(input: BlackjackInput, progress: (fraction: number) => void): BlackjackFrame[] {
  const env = blackjack.create()
  const counts = snapshotCounts(input.episodes, input.frames)
  const frames: BlackjackFrame[] = []
  const run = <G>(agent: Agent<G, BlackjackObservation, number>, read: (s: G) => Omit<BlackjackFrame, 'episodes'>) => {
    const training = trainingAlgorithm(env, agent, { episodes: input.episodes, checkpoints: false })
    let next = 0
    // One step per card dealt; a hand never lasts more than 11 cards, so the step cap only guards the loop.
    for (const { state } of iterate(training, { key: keyFromPath(input.seed, 0), maxSteps: 32 * input.episodes })) {
      while (next < counts.length && state.t === 0 && state.episode === counts[next]) {
        frames.push({ episodes: state.episode, ...read(state.agent) })
        next += 1
        progress(state.episode / input.episodes)
      }
    }
  }
  if (input.mode === 'evaluate') {
    const agent = offPolicyMonteCarloPrediction(env, { target: stickOn20, behaviour: stickOn20 })
    run(agent, (s) => ({
      values: grids((sum, card, ace) => s.V[code(sum, card, ace)]),
      hit: grids(() => Number.NaN),
    }))
  } else {
    const agent = monteCarloControl(env, { exploringStarts: true, gamma: 1 })
    run(agent, (s) => ({
      values: grids((sum, card, ace) => Math.max(s.Q[2 * code(sum, card, ace)], s.Q[2 * code(sum, card, ace) + 1])),
      hit: grids((sum, card, ace) => {
        const i = 2 * code(sum, card, ace)
        if (s.visits[i] === 0 && s.visits[i + 1] === 0) return Number.NaN
        return s.Q[i + 1] > s.Q[i] ? 1 : 0
      }),
    }))
  }
  return frames
}
