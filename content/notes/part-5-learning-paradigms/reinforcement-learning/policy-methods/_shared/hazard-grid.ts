/**
 * A constrained gridworld for the constrained-reinforcement-learning note: a 5 x 3 grid with the start in the bottom-left
 * corner, the goal in the bottom-right corner and a hazard wall of two cells in the middle column, open at the top.
 * Each move slips to one of the two perpendicular directions with a small probability. Reaching the goal pays 1 and
 * ends the episode; every step that lands in a hazard cell costs 1. The short route crosses the hazard on the bottom
 * row in 4 moves; the safe route climbs over the wall in 8.
 *
 * The tabular MDPs are omai's (`tabularMdp`), values come from omai's exact `policyEvaluation` and `qFromV`, the
 * discounted occupancy from `occupancyMeasure`, the constrained optimum from omai's `solveConstrainedMdp` (the linear
 * program over occupancy measures) and the primal-dual walk from omai's `primalDualPolicyGradientAlgorithm`.
 */
import {
  occupancyMeasure,
  policyEvaluation,
  primalDualPolicyGradientAlgorithm,
  qFromV,
  solveConstrainedMdp,
  tabularMdp,
  type TabularMdp,
} from 'omai-engine/rl'
import { iterate } from 'omai-engine/trace'

export const COLS = 5
export const ROWS = 3
export const N_STATES = COLS * ROWS
/** Up, right, down, left. */
export const MOVES: readonly (readonly [number, number])[] = [
  [0, 1],
  [1, 0],
  [0, -1],
  [-1, 0],
]
export const N_ACTIONS = MOVES.length
export const START = 0
export const GOAL = COLS - 1
export const HAZARDS: readonly number[] = [2, 7]

export const colOf = (s: number) => s % COLS
export const rowOf = (s: number) => Math.floor(s / COLS)
const cell = (c: number, r: number) => r * COLS + c

/** The state reached by moving from `s` in direction `m`; walls keep the agent in place. */
function moveFrom(s: number, m: number): number {
  const [dc, dr] = MOVES[m]
  const c = colOf(s) + dc
  const r = rowOf(s) + dr
  return c < 0 || c >= COLS || r < 0 || r >= ROWS ? s : cell(c, r)
}

/** The gridworld: its reward MDP and its cost MDP (same transitions, the hazard cost as reward). */
export interface HazardGrid {
  readonly reward: TabularMdp
  readonly cost: TabularMdp
  readonly gamma: number
}

/**
 * Build the gridworld.
 *
 * @param slip - Probability that a move goes to a perpendicular direction instead (half to each side).
 * @param gamma - The discount.
 */
export function hazardGrid(slip: number, gamma: number): HazardGrid {
  const transitions: number[][][] = []
  const r: number[][] = []
  const c: number[][] = []
  for (let s = 0; s < N_STATES; s++) {
    const rows: number[][] = []
    const rs: number[] = []
    const cs: number[] = []
    for (let a = 0; a < N_ACTIONS; a++) {
      const p = new Array<number>(N_STATES).fill(0)
      if (s === GOAL) p[s] = 1
      else {
        p[moveFrom(s, a)] += 1 - slip
        p[moveFrom(s, (a + 1) % 4)] += slip / 2
        p[moveFrom(s, (a + 3) % 4)] += slip / 2
      }
      rows.push(p)
      rs.push(s === GOAL ? 0 : p[GOAL])
      cs.push(s === GOAL ? 0 : HAZARDS.reduce((acc, h) => acc + p[h], 0))
    }
    transitions.push(rows)
    r.push(rs)
    c.push(cs)
  }
  const initial = Array.from({ length: N_STATES }, (_, s) => (s === START ? 1 : 0))
  const spec = { transitions, terminalStates: [GOAL], initial, gamma }
  return {
    reward: tabularMdp({ ...spec, rewards: r }),
    cost: tabularMdp({ ...spec, rewards: c }),
    gamma,
  }
}

/** A stochastic policy: action probabilities per state. */
export type Policy = number[][]

/** Expected discounted reward and cost from the start, and the action values of both, under a policy. */
export function evaluate(grid: HazardGrid, policy: Policy) {
  const vr = policyEvaluation(grid.reward, policy)
  const vc = policyEvaluation(grid.cost, policy)
  return {
    reward: vr[START],
    cost: vc[START],
    vr,
    vc,
    qr: qFromV(grid.reward, vr),
    qc: qFromV(grid.cost, vc),
  }
}

/** The discounted state occupancy of a policy from the start (sums to the expected discounted episode length). */
export const occupancy = (grid: HazardGrid, policy: Policy) => occupancyMeasure(grid.reward, policy).state

/**
 * The optimal policy of the constrained MDP: maximise the discounted reward subject to a discounted cost of at most
 * `limit`, the linear program over the discounted state-action occupancy (Altman 1999, omai `solveConstrainedMdp`).
 *
 * @returns The optimal reward and cost, the multiplier of the cost constraint, and the policy x(s, a) / sum_a x(s, a)
 *   (uniform where a state is never visited); `feasible` is false when no policy meets the limit.
 */
export function constrainedOptimum(grid: HazardGrid, limit: number) {
  const solved = solveConstrainedMdp(grid.reward, [grid.cost], [limit])
  if (!solved.feasible) return { feasible: false, reward: NaN, cost: NaN, lambda: NaN, policy: [] as Policy }
  return {
    feasible: true,
    reward: solved.reward,
    cost: solved.costs[0] ?? NaN,
    lambda: solved.multipliers[0] ?? NaN,
    policy: solved.policy,
  }
}

/** One iteration of the primal-dual method. */
export interface PrimalDualFrame {
  readonly iteration: number
  readonly lambda: number
  readonly reward: number
  readonly cost: number
  /** The reward and cost of the average of the policies so far (whose occupancies converge). */
  readonly averageReward: number
  readonly averageCost: number
  readonly policy: Policy
}

/**
 * The natural policy gradient primal-dual method (Ding et al. 2020) on a tabular softmax policy, with exact values (omai
 * `primalDualPolicyGradientAlgorithm`): the policy takes a natural-gradient step on the Lagrangian reward r - lambda c,
 * which for a softmax policy multiplies each probability by exp(eta A_L(s, a) / (1 - gamma)) and renormalises, where A_L
 * is the Lagrangian advantage; the multiplier takes a projected step lambda <- max(0, lambda + etaDual (J_c - limit)).
 * Starts from the uniform policy and lambda = 0.
 */
export function primalDualTrace(
  grid: HazardGrid,
  options: { limit: number; steps: number; policyRate: number; dualRate: number },
): PrimalDualFrame[] {
  const { limit, steps, policyRate, dualRate } = options
  const walk = primalDualPolicyGradientAlgorithm(grid.reward, grid.cost, { limit, policyRate, dualRate })
  return Array.from(iterate(walk, { maxSteps: steps }), ({ t, state }) => ({
    iteration: t,
    lambda: state.lambda,
    reward: state.reward,
    cost: state.cost,
    averageReward: state.averageReward,
    averageCost: state.averageCost,
    policy: state.policy,
  }))
}
