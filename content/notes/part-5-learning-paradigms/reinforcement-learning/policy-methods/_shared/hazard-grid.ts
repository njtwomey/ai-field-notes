/**
 * A constrained gridworld for the constrained-reinforcement-learning note: a 5 x 3 grid with the start in the bottom-left
 * corner, the goal in the bottom-right corner and a hazard wall of two cells in the middle column, open at the top.
 * Each move slips to one of the two perpendicular directions with a small probability. Reaching the goal pays 1 and
 * ends the episode; every step that lands in a hazard cell costs 1. The short route crosses the hazard on the bottom
 * row in 4 moves; the safe route climbs over the wall in 8.
 *
 * The tabular MDPs are omai's (`tabularMdp`), values come from omai's exact `policyEvaluation` and `qFromV`, the
 * discounted occupancy from `occupancyMeasure`, and the constrained optimum from omai's `linprog`. Two general
 * methods the engine lacks are composed here (OMAI_ENGINE_GAPS.md): `constrainedOptimum`, the linear program of a
 * constrained MDP over occupancy measures, and `primalDualTrace`, the natural policy gradient primal-dual method on a
 * tabular softmax policy.
 */
import { linprog } from 'omai-engine/optim'
import { occupancyMeasure, policyEvaluation, qFromV, tabularMdp, type TabularMdp } from 'omai-engine/rl'
import { toFlat } from 'omai-engine/tensor'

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

/** The gridworld: its reward MDP, its cost MDP (same transitions, the hazard cost as reward) and the slip. */
export interface HazardGrid {
  readonly reward: TabularMdp
  readonly cost: TabularMdp
  /** P(s' | s, a) as nested arrays, for the occupancy constraints of the linear program. */
  readonly transitions: number[][][]
  readonly r: number[][]
  readonly c: number[][]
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
    transitions,
    r,
    c,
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
 * `limit`, as a linear program over the discounted state-action occupancy x(s, a) (Altman 1999):
 * maximise sum r x subject to sum c x <= limit, x >= 0 and the flow constraints
 * sum_a x(s', a) - gamma sum_{s, a} P(s' | s, a) x(s, a) = mu0(s') for every non-goal state s'.
 * Stands in for a missing engine `solveConstrainedMdp` (OMAI_ENGINE_GAPS.md).
 *
 * @returns The optimal reward and cost, the multiplier of the cost constraint, and the policy x(s, a) / sum_a x(s, a)
 *   (uniform where a state is never visited); `feasible` is false when no policy meets the limit.
 */
export function constrainedOptimum(grid: HazardGrid, limit: number) {
  const states = Array.from({ length: N_STATES }, (_, s) => s).filter((s) => s !== GOAL)
  const index = (s: number, a: number) => states.indexOf(s) * N_ACTIONS + a
  const n = states.length * N_ACTIONS
  const cVec = new Array<number>(n).fill(0)
  const costRow = new Array<number>(n).fill(0)
  for (const s of states)
    for (let a = 0; a < N_ACTIONS; a++) {
      cVec[index(s, a)] = -grid.r[s][a]
      costRow[index(s, a)] = grid.c[s][a]
    }
  const aEq = states.map((target) => {
    const row = new Array<number>(n).fill(0)
    for (const s of states)
      for (let a = 0; a < N_ACTIONS; a++) {
        row[index(s, a)] -= grid.gamma * grid.transitions[s][a][target]
        if (s === target) row[index(s, a)] += 1
      }
    return row
  })
  const bEq = states.map((s) => (s === START ? 1 : 0))
  const result = linprog({ c: cVec, aUb: [costRow], bUb: [limit], aEq, bEq })
  if (result.status !== 'optimal') return { feasible: false, reward: NaN, cost: NaN, lambda: NaN, policy: [] as Policy }
  const x = toFlat(result.x)
  const policy: Policy = Array.from({ length: N_STATES }, (_, s) => {
    if (s === GOAL) return new Array<number>(N_ACTIONS).fill(1 / N_ACTIONS)
    const row = Array.from({ length: N_ACTIONS }, (_, a) => Math.max(0, x[index(s, a)]))
    const total = row.reduce((p, q) => p + q, 0)
    return total > 1e-12 ? row.map((v) => v / total) : new Array<number>(N_ACTIONS).fill(1 / N_ACTIONS)
  })
  const cost = costRow.reduce((acc, w, i) => acc + w * x[i], 0)
  return { feasible: true, reward: -result.fun, cost, lambda: -toFlat(result.marginals.ineqlin)[0], policy }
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
 * The natural policy gradient primal-dual method (Ding et al. 2020) on a tabular softmax policy, with exact values:
 * the policy takes a natural-gradient step on the Lagrangian reward r - lambda c, which for a softmax policy multiplies
 * each probability by exp(eta A_L(s, a) / (1 - gamma)) and renormalises, where A_L is the Lagrangian advantage; the
 * multiplier takes a projected step lambda <- max(0, lambda + etaDual (J_c - limit)). Starts from the uniform policy and
 * lambda = 0. Stands in for a missing engine `primalDualPolicyGradient` (OMAI_ENGINE_GAPS.md).
 */
export function primalDualTrace(
  grid: HazardGrid,
  options: { limit: number; steps: number; policyRate: number; dualRate: number },
): PrimalDualFrame[] {
  const { limit, steps, policyRate, dualRate } = options
  let policy: Policy = Array.from({ length: N_STATES }, () => new Array<number>(N_ACTIONS).fill(1 / N_ACTIONS))
  let lambda = 0
  let sumReward = 0
  let sumCost = 0
  const frames: PrimalDualFrame[] = []
  for (let k = 0; k <= steps; k++) {
    const e = evaluate(grid, policy)
    sumReward += e.reward
    sumCost += e.cost
    frames.push({
      iteration: k,
      lambda,
      reward: e.reward,
      cost: e.cost,
      averageReward: sumReward / (k + 1),
      averageCost: sumCost / (k + 1),
      policy,
    })
    if (k === steps) break
    const scale = policyRate / (1 - grid.gamma)
    policy = policy.map((row, s) => {
      const v = e.vr[s] - lambda * e.vc[s]
      const w = row.map((p, a) => p * Math.exp(scale * (e.qr[s][a] - lambda * e.qc[s][a] - v)))
      const total = w.reduce((p, q) => p + q, 0)
      return w.map((x) => x / total)
    })
    lambda = Math.max(0, lambda + dualRate * (e.cost - limit))
  }
  return frames
}
