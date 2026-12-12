/**
 * The optimal denoiser of a small 2-d data set, for the figure of regularised-autoencoders, composed from engine calls.
 * The data distribution is the training points, each widened to a narrow Gaussian of standard deviation `spread`
 * (omai-engine's `gaussianMixtureTruth`). Under Gaussian corruption x̃ = x + σ ε the noised density is again a
 * mixture, so the engine gives its exact score; the optimal denoising autoencoder under squared error is
 * E[x | x̃] = x̃ + σ² ∇ log p_σ(x̃) (Tweedie's formula), and its Jacobian is Cov[x | x̃] / σ², assembled here from the
 * engine's responsibilities and decomposed with `eigh`.
 */
import { eigh } from 'omai-engine/numerics/linalg'
import { defineSchedule, gaussianMixtureTruth } from 'omai-engine/stochastic'
import { toArray } from 'omai-engine/tensor'

/** A constant-noise schedule: x̃ = x + σ ε at every time. */
const constantNoise = (sigma: number) =>
  defineSchedule({ name: 'constant', kind: 've', tMin: 0.5, tMax: 0.5, alpha: () => 1, sigma: () => sigma })

/** The optimal denoiser at one corrupted point. */
export interface DenoisedPoint {
  /** E[x | x̃]. */
  readonly mean: [number, number]
  /** The Jacobian of the denoiser, Cov[x | x̃] / σ², row-major 2 × 2. */
  readonly jacobian: [number, number, number, number]
  /** Its eigenvalues (ascending) and unit eigenvectors (as columns: [v₁x, v₂x, v₁y, v₂y]). */
  readonly sensitivities: [number, number]
  readonly directions: [number, number, number, number]
}

/**
 * The optimal denoising autoencoder of a point set under Gaussian corruption.
 *
 * @param points - The training points.
 * @param spread - The standard deviation each point is widened by.
 * @returns The residual field on a grid and the denoiser at single points.
 */
export function optimalDenoiser(points: readonly (readonly number[])[], spread: number) {
  const truth = gaussianMixtureTruth({ means: points.map((p) => [...p]), stds: spread })
  const s2 = spread * spread

  /** E[x | x̃] − x̃ = σ² ∇ log p_σ(x̃) at each row. */
  const residuals = (xs: readonly (readonly number[])[], sigma: number): number[][] => {
    if (xs.length === 0) return []
    const score = toArray(
      truth.score(
        xs.map((x) => [...x]),
        constantNoise(sigma),
        0.5,
      ),
    ) as number[][]
    return score.map((g) => [(g[0] ?? 0) * sigma * sigma, (g[1] ?? 0) * sigma * sigma])
  }

  /** The denoiser and its Jacobian at one corrupted point. */
  const at = (x: readonly [number, number], sigma: number): DenoisedPoint => {
    const v2 = sigma * sigma
    const r = (toArray(truth.responsibilities([[x[0], x[1]]], constantNoise(sigma), 0.5)) as number[][])[0] ?? []
    // Each component's posterior: mean (σ² p_k + s² x̃) / (s² + σ²), covariance s² σ² / (s² + σ²) I.
    const w = 1 / (s2 + v2)
    let mx = 0
    let my = 0
    let sxx = 0
    let sxy = 0
    let syy = 0
    points.forEach((p, k) => {
      const rk = r[k] ?? 0
      const ax = (v2 * (p[0] ?? 0) + s2 * x[0]) * w
      const ay = (v2 * (p[1] ?? 0) + s2 * x[1]) * w
      mx += rk * ax
      my += rk * ay
      sxx += rk * ax * ax
      sxy += rk * ax * ay
      syy += rk * ay * ay
    })
    const within = s2 * v2 * w
    const cov = [sxx - mx * mx + within, sxy - mx * my, sxy - mx * my, syy - my * my + within]
    const jacobian = cov.map((c) => c / v2) as [number, number, number, number]
    const e = eigh([
      [jacobian[0], jacobian[1]],
      [jacobian[2], jacobian[3]],
    ])
    const values = toArray(e.eigenvalues) as number[]
    const vectors = toArray(e.eigenvectors) as number[][]
    return {
      mean: [mx, my],
      jacobian,
      sensitivities: [values[0] ?? 0, values[1] ?? 0],
      directions: [vectors[0]?.[0] ?? 1, vectors[0]?.[1] ?? 0, vectors[1]?.[0] ?? 0, vectors[1]?.[1] ?? 1],
    }
  }

  return { residuals, at }
}
