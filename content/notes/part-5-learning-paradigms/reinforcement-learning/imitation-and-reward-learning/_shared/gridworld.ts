/**
 * A small gridworld with feature rewards, for the inverse-RL, adversarial-imitation and preference notes: cells
 * numbered s = y * width + x (y = 0 the bottom row), four moves (up, right, down, left) that go ahead with probability
 * 1 - slip and to either side with slip / 2, walls at the edges (a blocked move stays put), no terminal state. The reward
 * of a state is linear in its features, r(s) = theta . phi(s); omai's `tabularMdp` holds the model.
 */
import { categorical, keyFromPath } from 'omai-engine/random'
import { runEpisode, tabularEnv, tabularMdp, type TabularMdp } from 'omai-engine/rl'
import { scene } from 'omai-engine/scene'

/** The move of each action (up, right, down, left) in cells. */
export const MOVES: readonly (readonly [number, number])[] = [
  [0, 1],
  [1, 0],
  [0, -1],
  [-1, 0],
]

export type GridSpec = {
  readonly width: number
  readonly height: number
  readonly slip: number
  readonly gamma: number
  readonly start: number
}

/** The cell reached from `s` by move `a` (the same cell when the move leaves the grid). */
export function moveFrom(g: GridSpec, s: number, a: number): number {
  const x = s % g.width
  const y = Math.floor(s / g.width)
  const [dx, dy] = MOVES[a]
  const nx = x + dx
  const ny = y + dy
  return nx < 0 || ny < 0 || nx >= g.width || ny >= g.height ? s : ny * g.width + nx
}

/** The MDP of the grid with reward r(s) for every action taken in s, starting at `g.start`. */
export function gridMdp(g: GridSpec, reward: readonly number[]): TabularMdp {
  const n = g.width * g.height
  const transitions = Array.from({ length: n }, (_, s) =>
    MOVES.map((_, a) => {
      const row = new Array<number>(n).fill(0)
      row[moveFrom(g, s, a)] += 1 - g.slip
      row[moveFrom(g, s, (a + 1) % 4)] += g.slip / 2
      row[moveFrom(g, s, (a + 3) % 4)] += g.slip / 2
      return row
    }),
  )
  const rewards = Array.from({ length: n }, (_, s) => MOVES.map(() => reward[s] ?? 0))
  const initial = Array.from({ length: n }, (_, s) => (s === g.start ? 1 : 0))
  return tabularMdp({ transitions, rewards, initial, gamma: g.gamma })
}

/** r(s) = theta . phi(s). */
export const linearReward = (features: readonly (readonly number[])[], theta: readonly number[]) =>
  features.map((phi) => phi.reduce((acc, f, j) => acc + f * (theta[j] ?? 0), 0))

/** The grid as an omai tabular environment with reward r(s) for every action taken in s. */
export function gridEnv(g: GridSpec, reward: readonly number[]) {
  const n = g.width * g.height
  return tabularEnv({
    id: 'FeatureGrid-v0',
    description: 'a gridworld with feature rewards',
    nStates: n,
    nActions: 4,
    initial: Array.from({ length: n }, (_, s) => (s === g.start ? 1 : 0)),
    transitions: (s, a) =>
      [
        { p: 1 - g.slip, next: moveFrom(g, s, a) },
        { p: g.slip / 2, next: moveFrom(g, s, (a + 1) % 4) },
        { p: g.slip / 2, next: moveFrom(g, s, (a + 3) % 4) },
      ]
        .filter((o) => o.p > 0)
        .map((o) => ({ probability: o.p, state: o.next, reward: reward[s] ?? 0, terminated: false })),
    render: () => scene(1, 1, []),
  })
}

/**
 * Episodes of a stochastic policy (action probabilities per state) from the start, `length` states each, by omai's
 * `runEpisode`; episode i uses the key `keyFromPath(seed, i)`, so more episodes keep the earlier ones.
 */
export function sampleTrajectories(
  g: GridSpec,
  policy: readonly (readonly number[])[],
  count: number,
  length: number,
  seed: number,
): number[][] {
  const env = gridEnv(g, [])
  const act = (s: number, k: Parameters<typeof categorical>[0]) => categorical(k, policy[s], [1]).data[0]
  return Array.from({ length: count }, (_, i) =>
    runEpisode(env, act, keyFromPath(seed, i), { maxSteps: length - 1 }).states.slice(0, length),
  )
}
