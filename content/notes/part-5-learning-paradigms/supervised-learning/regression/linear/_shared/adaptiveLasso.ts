/**
 * The adaptive lasso and the sparse-recovery study, composed on omai.
 *
 * `adaptiveLassoPath` stands in for a missing engine estimator (OMAI_ENGINE_GAPS.md, linear-1): the adaptive lasso
 * with weights 1/|ŵⱼ|^ν from an initial least-squares fit (omai's `lstsq`) is the lasso on the columns rescaled by
 * |ŵⱼ|^ν, so omai's exact `larsPath` runs on the rescaled columns and the coefficients are scaled back.
 *
 * `thresholdingCurves` gives the one-coefficient (orthonormal-design) estimates of each penalty from omai's
 * proximal operators: `proxL1`, `proxHardThreshold`, `proxScad` and `proxMcp`.
 */
import { larsPath } from 'omai-engine/linear'
import { lstsq } from 'omai-engine/numerics/linalg'
import { proxHardThreshold, proxL1, proxMcp, proxScad } from 'omai-engine/optim'
import { Generator, keyFromPath } from 'omai-engine/random'
import { toArray, toFlat } from 'omai-engine/tensor'

/** The estimate of one coefficient under each penalty, as a function of its least-squares value z. */
export interface ThresholdingCurves {
  z: number[]
  lasso: number[]
  hard: number[]
  adaptive: number[]
  scad: number[]
  mcp: number[]
}

/** Thresholding functions on z ∈ [−range, range] for penalty λ, SCAD's a, MCP's γ and the adaptive exponent ν. */
export function thresholdingCurves(
  lambda: number,
  a: number,
  gamma: number,
  nu: number,
  range = 5,
): ThresholdingCurves {
  const z = Array.from({ length: 801 }, (_, k) => -range + (2 * range * k) / 800)
  // The adaptive threshold λ/|z|^ν is infinite at z = 0, where every estimate is 0 anyway.
  const adaptiveThreshold = z.map((v) => (v === 0 ? 1e300 : lambda / Math.abs(v) ** nu))
  return {
    z,
    lasso: toFlat(proxL1(z, lambda)),
    // The ℓ₀ penalty μ·1[w ≠ 0] hard-thresholds at √(2μ); μ = λ²/2 puts the threshold at λ.
    hard: toFlat(proxHardThreshold(z, 1, (lambda * lambda) / 2)),
    adaptive: toFlat(proxL1(z, adaptiveThreshold)),
    scad: toFlat(proxScad(z, 1, lambda, a)),
    mcp: toFlat(proxMcp(z, 1, lambda, gamma)),
  }
}

/** The lasso path of LARS with coefficients indexed [knot][feature]. */
type Path = { coefs: number[][] }

/**
 * The adaptive-lasso path: weights 1/|ŵⱼ|^ν from least squares on centred data, the LARS–lasso path on the rescaled
 * columns xⱼ|ŵⱼ|^ν, and coefficients mapped back to the original columns.
 */
export function adaptiveLassoPath(data: { x: number[][]; y: number[] }, nu = 1): Path {
  const n = data.y.length
  const p = data.x[0].length
  const xMean = Array.from({ length: p }, (_, j) => data.x.reduce((s, r) => s + r[j], 0) / n)
  const yMean = data.y.reduce((s, v) => s + v, 0) / n
  const initial = toFlat(
    lstsq(
      data.x.map((r) => r.map((v, j) => v - xMean[j])),
      data.y.map((v) => v - yMean),
    ),
  )
  const scale = initial.map((w) => Math.abs(w) ** nu)
  const path = larsPath({ x: data.x.map((r) => r.map((v, j) => v * scale[j])), y: data.y }, { method: 'lasso' })
  return { coefs: path.coefs.map((c) => c.map((v, j) => v * scale[j])) }
}

/** Whether some knot of the path has exactly the support {0, …, s − 1}. */
const recovers = (path: Path, s: number) => path.coefs.some((c) => c.every((v, j) => (j < s ? v !== 0 : v === 0)))

/** Correlations of the decoy with each true feature: 0, 0.05, …, 0.70. */
export const DECOY_RHOS = Array.from({ length: 15 }, (_, k) => k * 0.05)
export const DECOY_FEATURES = 8

/**
 * One draw of the decoy design: x₁, x₂ and five noise features independent N(0, 1); the decoy x₃ =
 * ρx₁ + ρx₂ + √(1 − 2ρ²) z has unit variance and correlation ρ with each of x₁ and x₂; y = x₁ + x₂ + σε.
 */
export function decoySample(rho: number, n: number, noise: number, seed: number, rep: number) {
  const g = new Generator(keyFromPath(seed, 4, Math.round(rho * 100), rep))
  const z = toArray(g.normal([n, DECOY_FEATURES])) as number[][]
  const eps = toFlat(g.normal([n]))
  const c = Math.sqrt(Math.max(0, 1 - 2 * rho * rho))
  const x = z.map((row) => {
    const r = [...row]
    r[2] = rho * row[0] + rho * row[1] + c * row[2]
    return r
  })
  return { x, y: x.map((row, i) => row[0] + row[1] + noise * eps[i]) }
}

export interface RecoveryInput {
  n: number
  noise: number
  reps: number
  seed: number
}

export interface Recovery {
  rhos: number[]
  /** Share of draws in which some point of the path selects exactly {x₁, x₂}. */
  lasso: number[]
  adaptive: number[]
}

/** The recovery study: for each decoy correlation, the share of draws each path recovers the true support. */
export function recoveryStudy(input: RecoveryInput, progress?: (fraction: number) => void): Recovery {
  const lasso: number[] = []
  const adaptive: number[] = []
  DECOY_RHOS.forEach((rho, k) => {
    let hitsLasso = 0
    let hitsAdaptive = 0
    for (let r = 0; r < input.reps; r++) {
      const data = decoySample(rho, input.n, input.noise, input.seed, r)
      if (recovers(larsPath(data, { method: 'lasso' }), 2)) hitsLasso++
      if (recovers(adaptiveLassoPath(data, 1), 2)) hitsAdaptive++
    }
    lasso.push(hitsLasso / input.reps)
    adaptive.push(hitsAdaptive / input.reps)
    progress?.((k + 1) / DECOY_RHOS.length)
  })
  return { rhos: DECOY_RHOS, lasso, adaptive }
}
