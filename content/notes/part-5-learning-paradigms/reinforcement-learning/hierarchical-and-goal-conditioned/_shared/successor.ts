/**
 * The successor representation on the four-rooms layout (omai `FOUR_ROOMS`). The policy is the uniform random walk,
 * and no cell ends it.
 *
 * The exact M = (I - gamma P)^{-1} is omai's `successorMatrix` of the walk, and the TD(0) estimate of M from one random
 * walk is omai's `successorTd` on the walk's steps.
 */
import { Generator, keyFromPath } from 'omai-engine/random'
import { successorMatrix as successorOf, successorTd as successorTdOf, tabularMdp } from 'omai-engine/rl'
import { FOUR_ROOMS } from 'omai-engine/worlds'
import { gridLayout } from './layout'

export const ROOMS = gridLayout(FOUR_ROOMS)
export const N_STATES = ROOMS.cells.length

/**
 * The transition matrix P[s][s'] of the uniform random policy on four rooms, row-major in a flat array. Each of the four
 * moves has probability 1/4, and a move into a wall leaves the walker in place. This is also the random policy's matrix
 * under omai's slippery four rooms: a move that succeeds with probability 2/3 and otherwise goes one of the other three
 * ways (1/9 each) still goes each way with probability 1/4 when the intended move is uniform. No cell ends the walk.
 */
export function randomWalkMatrix(): Float64Array {
  const n = ROOMS.cells.length
  const P = new Float64Array(n * n)
  const moves = [
    [-1, 0],
    [0, 1],
    [1, 0],
    [0, -1],
  ] as const
  ROOMS.cells.forEach(([r, c], s) => {
    for (const [dr, dc] of moves) {
      const next = ROOMS.cellAt(r + dr, c + dc)
      const j = next >= 0 ? next : s
      P[s * n + j] = (P[s * n + j] ?? 0) + 1 / moves.length
    }
  })
  return P
}

/** A transition matrix (n x n, row-major) as a one-action MDP that never ends, so that its policy is that action. */
function walkMdp(P: Float64Array, n: number) {
  const rows = Array.from({ length: n }, (_, i) => [Array.from(P.subarray(i * n, (i + 1) * n))])
  return tabularMdp({ transitions: rows, rewards: rows.map(() => [0]) })
}

/** The successor matrix M = (I - gamma P)^{-1} of a transition matrix (n x n, row-major), as rows. */
export function successorMatrix(P: Float64Array, n: number, gamma: number): number[][] {
  return successorOf(walkMdp(P, n), new Array<number>(n).fill(0), gamma)
}

/** One random walk of `steps` moves under P from a uniformly drawn start, as (state, next state) pairs. */
function* randomWalk(
  P: Float64Array,
  n: number,
  steps: number,
  seed: number,
): IterableIterator<readonly [number, number]> {
  const gen = new Generator(keyFromPath(seed, 7))
  const u = gen.uniform([Math.max(1, steps + 1)]).data
  let s = Math.min(n - 1, Math.floor((u[0] ?? 0) * n))
  for (let t = 1; t <= steps; t++) {
    // Sample s' from row s of P by inverse CDF.
    const x = u[t] ?? 0
    let next = n - 1
    let c = 0
    for (let j = 0; j < n; j++) {
      c += P[s * n + j] ?? 0
      if (x < c) {
        next = j
        break
      }
    }
    yield [s, next]
    s = next
  }
}

/**
 * TD(0) learning of the successor matrix along one random walk of `steps` moves from a uniformly drawn start: after
 * each move s -> s', the row M(s, .) moves towards e_s + gamma M(s', .) with step size alpha. Seeded by omai keys.
 */
export function successorTd(P: Float64Array, n: number, gamma: number, steps: number, alpha: number, seed: number) {
  return successorTdOf(randomWalk(P, n, steps, seed), n, { gamma, alpha })
}
