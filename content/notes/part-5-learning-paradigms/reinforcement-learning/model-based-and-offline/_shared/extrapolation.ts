/**
 * The extrapolation-error figure of the note on offline reinforcement learning: one state, a continuous action
 * a in [-1, 1] and a known reward curve. A behaviour policy logs n actions from a Gaussian, with noisy rewards. A
 * polynomial fitted by least squares (omai `polyfit`) plays the learned Q-function. Three ways of choosing an action from
 * it are compared: the unconstrained maximum over all actions (what the max in Q-learning does), a batch-constrained
 * choice in the manner of BCQ (the best of a few actions sampled from a Gaussian fitted to the data, each nudged by at
 * most Φ), and a support constraint in the manner of BEAR (the maximum over actions whose estimated behaviour density
 * is at least ε).
 */
import { meanOf, varianceOf } from 'omai-engine/base'
import { polyfit, polyval } from 'omai-engine/numerics/polynomial'
import { normalPdf } from 'omai-engine/numerics/special'
import { Generator, keyFromPath } from 'omai-engine/random'
import { toFlat } from 'omai-engine/tensor'

export const GRID = Array.from({ length: 401 }, (_, i) => -1 + i / 200)
/** The true expected reward of an action, best at a = 0.4. */
export const trueReward = (a: number) => 1 - 2 * (a - 0.4) ** 2
const NOISE = 0.1

export interface ExtrapolationInput {
  readonly n: number
  readonly mean: number
  readonly sd: number
  readonly degree: number
  /** BCQ: actions sampled from the behaviour model, and the largest nudge. */
  readonly samples: number
  readonly phi: number
  /** Support constraint: the smallest behaviour density allowed. */
  readonly epsilon: number
  readonly seed: number
}

export interface Choice {
  readonly action: number
  /** The fitted Q-value of the action, and its true expected reward. */
  readonly believed: number
  readonly actual: number
}

export interface ExtrapolationResult {
  readonly actions: number[]
  readonly rewards: number[]
  readonly q: number[]
  readonly truth: number[]
  readonly density: number[]
  readonly naive: Choice
  readonly bcq: Choice & { readonly candidates: number[] }
  readonly support: Choice
  readonly best: Choice
}

const clip = (a: number) => Math.min(1, Math.max(-1, a))

/** The logged data, which change only with the behaviour policy, the dataset size and the seed. */
export function loggedData(n: number, mean: number, sd: number, seed: number) {
  const g = new Generator(keyFromPath(seed, 1))
  const actions = Array.from(g.normal([n], mean, sd).data, clip)
  const noise = g.normal([n], 0, NOISE).data
  const rewards = actions.map((a, i) => trueReward(a) + (noise[i] ?? 0))
  return { actions, rewards }
}

export function extrapolationStudy(inp: ExtrapolationInput): ExtrapolationResult {
  const { n, mean, sd, degree, samples, phi, epsilon, seed } = inp
  const { actions, rewards } = loggedData(n, mean, sd, seed)
  const coef = polyfit(actions, rewards, Math.min(degree, n - 1))
  const qAt = (xs: readonly number[]) => toFlat(polyval(xs, coef))
  const q = qAt(GRID)
  const truth = GRID.map(trueReward)
  // The behaviour model: a Gaussian with the sample mean and standard deviation of the logged actions.
  const mu = meanOf(actions)
  const s = Math.max(1e-3, Math.sqrt(varianceOf(actions, 1)))
  const density = toFlat(normalPdf(GRID.map((a) => (a - mu) / s))).map((d) => d / s)
  const choose = (a: number, believed: number): Choice => ({ action: a, believed, actual: trueReward(a) })
  const argmax = (allowed: (i: number) => boolean) => {
    let best = -1
    for (let i = 0; i < GRID.length; i++) if (allowed(i) && (best < 0 || (q[i] ?? 0) > (q[best] ?? 0))) best = i
    return best
  }
  const iNaive = argmax(() => true)
  const iSupport = argmax((i) => (density[i] ?? 0) >= epsilon)
  // BCQ: sample from the behaviour model, nudge each sample by at most phi towards higher Q, keep the best.
  const g = new Generator(keyFromPath(seed, 2))
  const candidates = Array.from(g.normal([samples], mu, s).data, clip)
  const nudges = Array.from({ length: 21 }, (_, k) => -phi + (2 * phi * k) / 20)
  let bcqAction = candidates[0] ?? mu
  let bcqValue = -Infinity
  for (const c of candidates) {
    const tries = nudges.map((d) => clip(c + d))
    const values = qAt(tries)
    values.forEach((v, k) => {
      if (v > bcqValue) {
        bcqValue = v
        bcqAction = tries[k] ?? c
      }
    })
  }
  return {
    actions,
    rewards,
    q,
    truth,
    density,
    naive: choose(GRID[iNaive] ?? 0, q[iNaive] ?? 0),
    bcq: { ...choose(bcqAction, bcqValue), candidates },
    support: iSupport < 0 ? choose(mu, qAt([mu])[0] ?? 0) : choose(GRID[iSupport] ?? 0, q[iSupport] ?? 0),
    best: choose(0.4, qAt([0.4])[0] ?? 0),
  }
}
