/**
 * What value decomposition can represent on a one-step cooperative matrix game, for the value-decomposition note.
 * VDN's joint value is a sum of per-agent utilities, and its best fit to the payoffs is a weighted least-squares
 * problem (engine `lstsq`). QMIX's joint value is a monotonic function of the utilities, and on a single state the
 * functions it can represent are exactly the payoff tables that increase along some ordering of each agent's actions;
 * its best fit is the best such table over all orderings, each a convex quadratic program (engine `quadprog`).
 */
import { linalg } from 'omai-engine/numerics'
import { quadprog } from 'omai-engine/optim'
import { toArray } from 'omai-engine/tensor'

/** The games of the figure. */
export type TeamGame = 'climbing' | 'penalty' | 'monotone'

/**
 * The shared payoff R[a1][a2] of a 3 x 3 team game. `k` is the penalty: the climbing game's miscoordination entries
 * (-30 in Claus and Boutilier's version) or the penalty game's off-diagonal corners.
 */
export function teamPayoffs(game: TeamGame, k: number): number[][] {
  if (game === 'climbing')
    return [
      [11, k, 0],
      [k, 7, 6],
      [0, 0, 5],
    ]
  if (game === 'penalty')
    return [
      [10, 0, k],
      [0, 2, 0],
      [k, 0, 10],
    ]
  return [
    [0, 1, 2],
    [1, 3, 5],
    [2, 5, 12],
  ]
}

/** A fitted joint value: the table, per-agent utilities where they exist, its greedy joint action and the error. */
export interface Fit {
  readonly q: number[][]
  readonly greedy: [number, number]
  /** Weighted mean squared error against the payoffs. */
  readonly error: number
  /** VDN: the utilities of agent 1 and agent 2. */
  readonly u?: [number[], number[]]
  /** Monotonic fit: the orderings of each agent's actions (lowest first). */
  readonly order?: [number[], number[]]
}

/** The joint action with the largest entry (the first, in row-major order, among ties). */
export function argmax2(q: readonly (readonly number[])[]): [number, number] {
  let best: [number, number] = [0, 0]
  q.forEach((row, i) => row.forEach((v, j) => v > (q[best[0]]?.[best[1]] ?? -Infinity) + 1e-9 && (best = [i, j])))
  return best
}

/**
 * Weights of the squared errors: 1 on the payoff-maximising joint action and `alpha` on the others (alpha = 1 is the
 * unweighted fit; alpha below 1 weights the best joint action more, as weighted QMIX does).
 */
export function weightsFor(r: readonly (readonly number[])[], alpha: number): number[][] {
  const [bi, bj] = argmax2(r)
  return r.map((row, i) => row.map((_, j) => (i === bi && j === bj ? 1 : alpha)))
}

function meanError(q: number[][], r: readonly (readonly number[])[], w: readonly (readonly number[])[]): number {
  let s = 0
  let z = 0
  q.forEach((row, i) =>
    row.forEach((v, j) => {
      const wij = w[i]?.[j] ?? 1
      s += wij * (v - (r[i]?.[j] ?? 0)) ** 2
      z += wij
    }),
  )
  return s / z
}

/** VDN's best joint value Q(a1, a2) = u1(a1) + u2(a2) by weighted least squares. */
export function vdnFit(r: readonly (readonly number[])[], w: readonly (readonly number[])[]): Fit {
  const m = r.length
  const n = r[0]?.length ?? 0
  const rows: number[][] = []
  const target: number[] = []
  for (let i = 0; i < m; i++)
    for (let j = 0; j < n; j++) {
      const s = Math.sqrt(w[i]?.[j] ?? 1)
      rows.push(Array.from({ length: m + n }, (_, c) => (c === i || c === m + j ? s : 0)))
      target.push(s * (r[i]?.[j] ?? 0))
    }
  const x = toArray(linalg.lstsq(rows, target)) as number[]
  const u1 = x.slice(0, m)
  const u2 = x.slice(m)
  const q = u1.map((a) => u2.map((b) => a + b))
  return { q, greedy: argmax2(q), error: meanError(q, r, w), u: [u1, u2] }
}

function permutations(n: number): number[][] {
  if (n <= 1) return [[0]]
  return permutations(n - 1).flatMap((p) =>
    Array.from({ length: n }, (_, k) => [...p.slice(0, k), n - 1, ...p.slice(k)]),
  )
}

/**
 * The best monotonic joint value: over every ordering of each agent's actions, the weighted least-squares table that
 * does not decrease along both orderings (a quadratic program), keeping the best.
 */
export function monotonicFit(r: readonly (readonly number[])[], w: readonly (readonly number[])[]): Fit {
  const m = r.length
  const n = r[0]?.length ?? 0
  const idx = (i: number, j: number) => i * n + j
  const P = Array.from({ length: m * n }, (_, a) =>
    Array.from({ length: m * n }, (_, b) => (a === b ? 2 * (w[Math.floor(a / n)]?.[a % n] ?? 1) : 0)),
  )
  const q0 = Array.from(
    { length: m * n },
    (_, a) => -2 * (w[Math.floor(a / n)]?.[a % n] ?? 1) * (r[Math.floor(a / n)]?.[a % n] ?? 0),
  )
  let best: Fit | undefined
  for (const s1 of permutations(m))
    for (const s2 of permutations(n)) {
      const G: number[][] = []
      const row = (lo: number, hi: number) =>
        Array.from({ length: m * n }, (_, c) => (c === lo ? 1 : c === hi ? -1 : 0))
      for (let a = 0; a + 1 < m; a++)
        for (let j = 0; j < n; j++) G.push(row(idx(s1[a] ?? 0, j), idx(s1[a + 1] ?? 0, j)))
      for (let b = 0; b + 1 < n; b++)
        for (let i = 0; i < m; i++) G.push(row(idx(i, s2[b] ?? 0), idx(i, s2[b + 1] ?? 0)))
      const x = toArray(quadprog({ P, q: q0, G, h: G.map(() => 0) }).x) as number[]
      const q = Array.from({ length: m }, (_, i) => x.slice(i * n, (i + 1) * n))
      const error = meanError(q, r, w)
      if (!best || error < best.error - 1e-9) best = { q, greedy: argmax2(q), error, order: [s1, s2] }
    }
  return best ?? { q: r.map((x) => [...x]), greedy: argmax2(r), error: 0 }
}
