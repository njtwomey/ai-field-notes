/**
 * Low-rank plus sparse decomposition for the robust PCA note, composed from engine proximal operators, with the
 * synthetic surveillance video it is shown on.
 *
 * - `principalComponentPursuit`: stands in for a missing engine function (see OMAI_ENGINE_GAPS.md,
 *   dimensionality-reduction-1). It solves min ‖L‖_* + λ‖S‖_1 subject to L + S = M with omai's `admm`, alternating
 *   `proxNuclear` (singular value thresholding) and `proxL1` (soft thresholding).
 * - `surveillanceVideo`: a static scene under slowly changing light (rank 2) with a block that crosses it, plus a
 *   share of pixels replaced by uniform noise; the truths the caption quotes come with it.
 */
import { svdvals } from 'omai-engine/numerics/linalg'
import { admm, proxL1, proxNuclear } from 'omai-engine/optim'
import { keyFromPath, uniform } from 'omai-engine/random'
import { toFlat } from 'omai-engine/tensor'

/** Matrices are arrays of rows. */
export type Rows = number[][]

/** The result of principal component pursuit. */
export interface PursuitResult {
  /** The low-rank part, the same shape as M. */
  low: Rows
  /** The sparse part, the same shape as M. */
  sparse: Rows
  /** ADMM iterations run, and whether Boyd's residual tests passed within the cap. */
  iterations: number
  converged: boolean
  /** The singular values of L, largest first. */
  singularValues: number[]
  /** ‖L‖_* + λ‖S‖_1 at the solution. */
  objective: number
}

/**
 * Principal component pursuit (Candès, Li, Ma and Wright 2011): min ‖L‖_* + λ‖S‖_1 subject to L + S = M, by omai's
 * `admm` on the splitting x = L, z = L − M (so the default constraint x − z = c holds with c = M and S = −z): the
 * x-update is singular value thresholding, L ← SVT_{1/ρ}(M + z − u) (`proxNuclear`), the z-update soft thresholding,
 * z ← soft_{λ/ρ}(L − M + u) (`proxL1`), with residual balancing of ρ from Candès et al.'s ρ₀ = mn / (4‖M‖₁).
 *
 * @param m - The data matrix, rows of equal length.
 * @param options - λ (default 1/√max(rows, cols)), Boyd's tolerances (default 1e-6) and the iteration cap (500).
 * @returns L, S, the iterations, the singular values of L and the objective.
 */
export function principalComponentPursuit(
  m: Rows,
  { lambda, tol = 1e-6, maxIter = 500 }: { lambda?: number; tol?: number; maxIter?: number } = {},
): PursuitResult {
  const rows = m.length
  const cols = m[0]?.length ?? 0
  const lam = lambda ?? 1 / Math.sqrt(Math.max(rows, cols))
  const c = m.flat()
  const l1 = c.reduce((s, v) => s + Math.abs(v), 0)
  const asRows = (v: ArrayLike<number>): Rows =>
    Array.from({ length: rows }, (_, i) => Array.from({ length: cols }, (_, j) => v[i * cols + j]))
  const result = admm(
    {
      xUpdate: (z, u, rho) => toFlat(proxNuclear(asRows(c.map((ci, k) => ci + z[k] - u[k])), 1 / rho)),
      zUpdate: (ax, u, rho) =>
        toFlat(
          proxL1(
            c.map((ci, k) => ax[k] - ci + u[k]),
            lam / rho,
          ),
        ),
      c,
    },
    {
      x0: c,
      z0: new Array<number>(c.length).fill(0),
      rho: (rows * cols) / (4 * Math.max(l1, 1e-12)),
      adaptiveRho: true,
      absTol: tol,
      relTol: tol,
      maxIterations: maxIter,
    },
  )
  const low = asRows(toFlat(result.x))
  const z = toFlat(result.z)
  const sparse = asRows(Array.from(z, (v) => -v))
  const singularValues = Array.from(toFlat(svdvals(low)))
  const objective = singularValues.reduce((s, v) => s + v, 0) + lam * z.reduce((s, v) => s + Math.abs(v), 0)
  return { low, sparse, iterations: result.iterations, converged: result.converged, singularValues, objective }
}

/** A synthetic surveillance clip: pixels × frames matrices of the observation and its true parts. */
export interface SurveillanceVideo {
  height: number
  width: number
  frames: number
  /** Observed frames, one column per frame: M[p][t] for pixel p (row-major) at frame t. */
  observed: Rows
  /** The true background, rank 2. */
  background: Rows
  /** The true foreground plus corruption: observed − background. */
  foreground: Rows
  /** Whether each entry is covered by the moving block or a corrupted pixel. */
  support: boolean[][]
}

/**
 * A static scene (a horizontal gradient with two dark buildings) lit by a gain that drifts from 0.75 to 1.15, plus a
 * lamp patch whose brightness flickers: background rank 2. A 3 × 3 block of intensity 1 crosses the scene from left
 * to right once. Then the share `corruption` of all entries is replaced by uniform noise on [0, 1].
 */
export function surveillanceVideo(
  seed: number,
  {
    height = 12,
    width = 24,
    frames = 40,
    corruption = 0,
  }: { height?: number; width?: number; frames?: number; corruption?: number } = {},
): SurveillanceVideo {
  const pixels = height * width
  const scene = Array.from({ length: pixels }, (_, p) => {
    const r = Math.floor(p / width)
    const c = p % width
    const building = (c >= 4 && c <= 7 && r >= 4) || (c >= 15 && c <= 19 && r >= 6)
    return building ? 0.15 : 0.35 + (0.3 * c) / (width - 1)
  })
  const lamp = Array.from({ length: pixels }, (_, p) => {
    const r = Math.floor(p / width)
    const c = p % width
    return Math.exp(-((r - 2) ** 2 + (c - 11) ** 2) / 6)
  })
  const gain = Array.from({ length: frames }, (_, t) => 0.75 + (0.4 * t) / Math.max(1, frames - 1))
  const flicker = Array.from({ length: frames }, (_, t) => 0.2 + 0.15 * Math.sin((2 * Math.PI * t) / 13))
  const background = scene.map((s, p) => gain.map((g, t) => g * s + flicker[t] * lamp[p]))
  const top = Math.floor(height / 2) - 1
  const u = toFlat(uniform(keyFromPath(0, 'surveillance', seed, 1), [pixels * frames]))
  const noise = toFlat(uniform(keyFromPath(0, 'surveillance', seed, 2), [pixels * frames]))
  const support: boolean[][] = background.map((row) => row.map(() => false))
  const observed = background.map((row, p) =>
    row.map((b, t) => {
      const r = Math.floor(p / width)
      const c = p % width
      const left = Math.round(((width + 3) * t) / Math.max(1, frames - 1)) - 3
      let v = b
      if (r >= top && r < top + 3 && c >= left && c < left + 3) {
        v = 1
        support[p][t] = true
      }
      if (u[p * frames + t] < corruption) {
        v = noise[p * frames + t]
        support[p][t] = true
      }
      return v
    }),
  )
  const foreground = observed.map((row, p) => row.map((v, t) => v - background[p][t]))
  return { height, width, frames, observed, background, foreground, support }
}
