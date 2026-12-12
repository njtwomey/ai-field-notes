/**
 * The Kuhn poker CFR study, in the site worker (see `./kuhn-cfr`): every variant's exploitability curve and the
 * average strategy's betting probabilities at the checkpoints.
 */
import { betProbability, type CfrVariant, cfrCurve } from './kuhn-cfr'

/** The variants of the figure, in drawing order. */
export const VARIANTS: readonly CfrVariant[] = ['cfr', 'cfr+', 'linear', 'discounted', 'mccfr']

/** The information sets whose probability of betting (or calling) the figure shows, with their equilibrium values. */
export const DECISIONS: readonly {
  readonly key: string
  readonly label: string
  /** The equilibrium probability for Kuhn's parameter alpha in [0, 1/3]. */
  readonly equilibrium: (alpha: number) => number
}[] = [
  { key: '0', label: '1st: J bets', equilibrium: (a) => a },
  { key: '1', label: '1st: Q bets', equilibrium: () => 0 },
  { key: '2', label: '1st: K bets', equilibrium: (a) => 3 * a },
  { key: '1pb', label: '1st: Q calls', equilibrium: (a) => a + 1 / 3 },
  { key: '0p', label: '2nd: J bets', equilibrium: () => 1 / 3 },
  { key: '1p', label: '2nd: Q bets', equilibrium: () => 0 },
  { key: '1b', label: '2nd: Q calls', equilibrium: () => 1 / 3 },
  { key: '2p', label: '2nd: K bets', equilibrium: () => 1 },
]

export interface KuhnInput {
  readonly iterations: number
  readonly seed: number
}

/** One variant's checkpoints, exploitability and betting probabilities (one row per checkpoint, one entry per decision). */
export interface KuhnCurve {
  readonly t: number[]
  readonly exploitability: number[]
  readonly bets: number[][]
}

export type KuhnStudy = Record<CfrVariant, KuhnCurve>

/** Run every variant for `iterations` iterations (Monte Carlo CFR with the seed). */
export function kuhnStudy(input: KuhnInput, progress: (fraction: number) => void): KuhnStudy {
  const out: Partial<KuhnStudy> = {}
  VARIANTS.forEach((v, k) => {
    const c = cfrCurve(v, input.iterations, input.seed)
    out[v] = {
      t: c.t,
      exploitability: c.exploitability,
      bets: c.policies.map((p) => DECISIONS.map((d) => betProbability(p, d.key))),
    }
    progress((k + 1) / VARIANTS.length)
  })
  return out as KuhnStudy
}
