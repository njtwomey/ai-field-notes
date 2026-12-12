/** A two-state hidden Markov model with six-sided dice: state 0 is the fair die, state 1 the loaded die. */
import { Generator, keyFromPath } from 'omai-engine/random'
import { learning } from 'omai-engine/pgm'
import { item } from 'omai-engine/tensor'

export type Casino = {
  /** P(fair → loaded) per roll. */
  toLoaded: number
  /** P(loaded → fair) per roll. */
  toFair: number
  /** P(six | loaded). The other five faces share the rest equally. */
  loadedSix: number
}

export const transition = (m: Casino): number[][] => [
  [1 - m.toLoaded, m.toLoaded],
  [m.toFair, 1 - m.toFair],
]

/** Emission probability of face `x` (1 to 6) from state `s`. */
export const emission = (m: Casino, s: number, x: number): number =>
  s === 0 ? 1 / 6 : x === 6 ? m.loadedSix : (1 - m.loadedSix) / 5

/** The chain starts from its stationary distribution. */
export const initial = (m: Casino): number[] => {
  const loaded = m.toLoaded / (m.toLoaded + m.toFair)
  return [1 - loaded, loaded]
}

/** Draw `n` hidden states and rolls. */
export function simulate(m: Casino, n: number, seed: number): { states: number[]; rolls: number[] } {
  const draws = new Generator(keyFromPath(0, seed))
  const uniform = () => item(draws.uniform([]))
  const A = transition(m)
  const states: number[] = []
  const rolls: number[] = []
  let s = uniform() < initial(m)[1] ? 1 : 0
  for (let t = 0; t < n; t++) {
    if (t > 0) s = uniform() < A[s][1] ? 1 : 0
    states.push(s)
    // Inverse transform over the six faces.
    let u = uniform()
    let face = 1
    while (face < 6 && u >= emission(m, s, face)) {
      u -= emission(m, s, face)
      face++
    }
    rolls.push(face)
  }
  return { states, rolls }
}

/** The rolls read under the model by the engine's hidden-Markov decoder (faces 1 to 6 are symbols 0 to 5). */
const decode = (m: Casino, rolls: number[]) =>
  learning.hmmDecode(
    {
      kind: 'categorical',
      start: initial(m),
      transition: transition(m),
      emission: [0, 1].map((s) => [1, 2, 3, 4, 5, 6].map((x) => emission(m, s, x))),
    },
    rolls.map((x) => x - 1),
  )

/** Forward–backward: P(state_t = loaded | all rolls) for every t and the log-likelihood log P(rolls). */
export function forwardBackward(m: Casino, rolls: number[]): { posterior: number[]; logLikelihood: number } {
  const { posteriors, logLikelihood } = decode(m, rolls)
  return { posterior: posteriors.map((p) => p[1] ?? 0), logLikelihood }
}

/** Viterbi: the single most probable state sequence. */
export const viterbi = (m: Casino, rolls: number[]): number[] => decode(m, rolls).path
