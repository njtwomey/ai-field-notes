/**
 * The short corridor of Sutton and Barto (Example 13.1), with one policy parameter shared by every state, and what a
 * trust-region step sees on it: the true change in return, the importance-weighted surrogate, PPO's clipped surrogate,
 * the penalised lower bound of TRPO's Theorem 1 and the KL trust region, all computed exactly from the model.
 *
 * Three cells and a goal: each step costs 1, the left wall keeps the agent in cell 0, and cell 1 swaps the actions
 * (left moves right, right moves left). The agent cannot tell the cells apart, so its policy is one probability p of
 * choosing right. The best such policy is p = 2 − √2 ≈ 0.586 when γ = 1. The environment stands in for an engine
 * `shortCorridor` (OMAI_ENGINE_GAPS.md, Parts V/VI build-out); the solvers are the engine's.
 */
import { relativeEntropy } from 'omai-engine/information'
import { brentq } from 'omai-engine/numerics/roots'
import { fminbound } from 'omai-engine/optim'
import { occupancyMeasure, policyEvaluation, qFromV, tabularMdp, type TabularMdp } from 'omai-engine/rl'
import { item } from 'omai-engine/tensor'

/** Cells 0, 1 and 2, then the goal (3). Actions: 0 left, 1 right. */
const TRANSITIONS = [
  [
    [1, 0, 0, 0],
    [0, 1, 0, 0],
  ],
  [
    [0, 0, 1, 0],
    [1, 0, 0, 0],
  ],
  [
    [0, 1, 0, 0],
    [0, 0, 0, 1],
  ],
  [
    [0, 0, 0, 1],
    [0, 0, 0, 1],
  ],
]
const REWARDS = [
  [-1, -1],
  [-1, -1],
  [-1, -1],
  [0, 0],
]
/** The non-terminal cells. */
export const CELLS = 3

/** The short corridor as a tabular MDP with discount γ, starting in cell 0. */
export function corridorMdp(gamma: number): TabularMdp {
  return tabularMdp({ transitions: TRANSITIONS, rewards: REWARDS, terminalStates: [3], initial: [1, 0, 0, 0], gamma })
}

/** The shared policy: right with probability p in every cell. */
export const corridorPolicy = (p: number) => Array.from({ length: CELLS + 1 }, () => [1 - p, p])

/** The expected discounted return from cell 0 of the policy p. */
export const corridorReturn = (mdp: TabularMdp, p: number) => policyEvaluation(mdp, corridorPolicy(p))[0]

/** KL(π_old ‖ π_new) of the two Bernoulli policies, the same in every cell. */
export const policyKl = (pOld: number, p: number) => item(relativeEntropy([1 - pOld, pOld], [1 - p, p]))

/** What one update from the policy pOld sees, for new policies p on a grid. */
export interface CorridorStudy {
  readonly p: number[]
  /** J(π_new) − J(π_old). */
  readonly improvement: number[]
  /** The surrogate L(π_new) = Σ_s ρ_old(s) Σ_a π_new(a | s) A_old(s, a). */
  readonly surrogate: number[]
  /** PPO's clipped surrogate in expectation over the old policy's states and actions. */
  readonly clipped: number[]
  /** The penalised surrogate L − C KL_max, a lower bound on the improvement (TRPO's Theorem 1). */
  readonly bound: number[]
  readonly kl: number[]
  /** J(π_old). */
  readonly oldReturn: number
  /** The old policy's advantages A[s][a] and discounted state visits ρ(s), in cells 0 to 2. */
  readonly advantages: number[][]
  readonly visits: number[]
  /** The penalty coefficient C = 4 max|A| γ / (1 − γ)² of the bound. */
  readonly penalty: number
  /** The policies p with KL(π_old ‖ π_p) ≤ δ: an interval around pOld. */
  readonly trustRegion: [number, number]
  /** TRPO's exact step: the surrogate's maximiser over the trust region. */
  readonly trpoStep: number
  /** The maximisers of the clipped surrogate, of the bound and of the true return. */
  readonly clipStep: number
  readonly boundStep: number
  readonly best: number
  /** The true change in return J(π_p) − J(π_old) at the TRPO step, the clipped maximum and the best policy. */
  readonly trpoChange: number
  readonly clipChange: number
  readonly bestChange: number
}

const clip = (r: number, eps: number) => Math.min(1 + eps, Math.max(1 - eps, r))

/**
 * The surrogate, clipped surrogate, bound and true improvement of every new policy p on a grid, for the old policy
 * pOld, discount γ, clip range ε and trust-region radius δ.
 */
export function corridorStudy(
  pOld: number,
  gamma: number,
  eps: number,
  delta: number,
  grid: readonly number[],
): CorridorStudy {
  const mdp = corridorMdp(gamma)
  const policy = corridorPolicy(pOld)
  const V = policyEvaluation(mdp, policy)
  const Q = qFromV(mdp, V)
  const advantages = Q.slice(0, CELLS).map((q, s) => q.map((v) => v - V[s]))
  const visits = occupancyMeasure(mdp, policy).state.slice(0, CELLS)
  const oldReturn = V[0]

  const surrogateAt = (p: number) =>
    visits.reduce((acc, rho, s) => acc + rho * (p * advantages[s][1] + (1 - p) * advantages[s][0]), 0)
  const clippedAt = (p: number) => {
    const ratios = [(1 - p) / (1 - pOld), p / pOld]
    const olds = [1 - pOld, pOld]
    return visits.reduce(
      (acc, rho, s) =>
        acc +
        rho *
          [0, 1].reduce((sum, a) => {
            const A = advantages[s][a]
            return sum + olds[a] * Math.min(ratios[a] * A, clip(ratios[a], eps) * A)
          }, 0),
      0,
    )
  }
  const maxAdvantage = Math.max(...advantages.flat().map(Math.abs))
  const penalty = (4 * maxAdvantage * gamma) / (1 - gamma) ** 2

  const improvement = grid.map((p) => corridorReturn(mdp, p) - oldReturn)
  const surrogate = grid.map(surrogateAt)
  const clipped = grid.map(clippedAt)
  const kl = grid.map((p) => policyKl(pOld, p))
  const bound = surrogate.map((l, i) => l - penalty * kl[i])

  // The trust region's ends solve KL(π_old ‖ π_p) = δ on either side of pOld; KL is monotone on each side.
  const lo = grid[0]
  const hi = grid[grid.length - 1]
  const edge = (a: number, b: number) =>
    policyKl(pOld, b) <= delta ? b : brentq((p) => policyKl(pOld, p) - delta, a, b).root
  const trustRegion: [number, number] = [edge(pOld, lo), edge(pOld, hi)]
  // The surrogate is linear in p, so its maximum over the interval is at the end its slope points to.
  const slope = surrogateAt(1) - surrogateAt(0)
  const trpoStep = slope >= 0 ? trustRegion[1] : trustRegion[0]
  // Each of the three is unimodal in p, so a bounded scalar search finds its maximiser.
  const argmax = (f: (p: number) => number) => fminbound((p) => -f(p), { bounds: [lo, hi], tol: 1e-7 }).x
  const clipStep = argmax(clippedAt)
  const best = argmax((p) => corridorReturn(mdp, p))
  const change = (p: number) => corridorReturn(mdp, p) - oldReturn
  return {
    p: [...grid],
    improvement,
    surrogate,
    clipped,
    bound,
    kl,
    oldReturn,
    advantages,
    visits,
    penalty,
    trustRegion,
    trpoStep,
    clipStep,
    boundStep: argmax((p) => surrogateAt(p) - penalty * policyKl(pOld, p)),
    best,
    trpoChange: change(trpoStep),
    clipChange: change(clipStep),
    bestChange: change(best),
  }
}
