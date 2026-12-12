/**
 * The successor representation on the four-rooms layout (omai `FOUR_ROOMS`). The policy is the uniform random walk,
 * and no cell ends it.
 *
 * `successorMatrix` and `successorTd` stand in for omai functions that are missing (OMAI_ENGINE_GAPS.md,
 * hierarchical-and-goal-conditioned-1): the exact M = (I - gamma P)^{-1} by omai `inv`, and the TD(0) estimate of M
 * from one random walk.
 */
import { inv } from 'omai-engine/numerics/linalg'
import { Generator, keyFromPath } from 'omai-engine/random'
import { fromStorage, toFlat } from 'omai-engine/tensor'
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

/** The successor matrix M = (I - gamma P)^{-1} of a transition matrix (n x n, row-major), as rows. */
export function successorMatrix(P: Float64Array, n: number, gamma: number): number[][] {
  const A = new Float64Array(n * n)
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) A[i * n + j] = (i === j ? 1 : 0) - gamma * (P[i * n + j] ?? 0)
  const flat = toFlat(inv(fromStorage(A, [n, n], 'float64')))
  return Array.from({ length: n }, (_, i) => flat.slice(i * n, (i + 1) * n))
}

/**
 * TD(0) learning of the successor matrix along one random walk of `steps` moves from a uniformly drawn start: after
 * each move s -> s', the row M(s, .) moves towards e_s + gamma M(s', .) with step size alpha. Seeded by omai keys.
 */
export function successorTd(P: Float64Array, n: number, gamma: number, steps: number, alpha: number, seed: number) {
  const M = Array.from({ length: n }, () => new Float64Array(n))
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
    const row = M[s] as Float64Array
    const ahead = M[next] as Float64Array
    for (let j = 0; j < n; j++)
      row[j] = (row[j] ?? 0) + alpha * ((j === s ? 1 : 0) + gamma * (ahead[j] ?? 0) - (row[j] ?? 0))
    s = next
  }
  return M.map((row) => Array.from(row))
}
