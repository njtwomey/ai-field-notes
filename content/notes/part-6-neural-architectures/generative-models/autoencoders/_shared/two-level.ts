/**
 * A two-level latent-variable model on the plane with exact inference on a grid, for the figure of
 * hierarchical-variational-autoencoders, composed from engine calls. The top latent z₂ ~ N(0, 1) sets the angle
 * φ(z₂) = 2π Φ(z₂) around a ring (Φ the standard normal CDF); the lower latent z₁ | z₂ ~ N(a sin(3φ), s₁²) sets the
 * radial offset; the observation is x | z₁, z₂ ~ N((R + ρ z₁)(cos φ, sin φ), s₀² I). Log densities come from
 * omai-engine/dists, draws from omai-engine/random, and the normaliser from `logsumexp`. On a grid over (z₂, z₁) the
 * exact top-down posterior p(z₂ | x) p(z₁ | z₂, x) gives every term of the hierarchical ELBO.
 */
import { normal } from 'omai-engine/dists'
import { Generator, keyFromPath } from 'omai-engine/random'
import { linspace, logsumexp, toFlat } from 'omai-engine/tensor'

/** The model's constants. */
export const TWO_LEVEL = { radius: 1.5, lobes: 3, amplitude: 1, lowerSd: 0.35, radial: 0.35, noise: 0.1 } as const

const STD = normal(0, 1)
const LOG_2PI = Math.log(2 * Math.PI)

/** The angle of a top-level value. */
export function angleOf(z2: number): number {
  return 2 * Math.PI * Number(toFlat(STD.cdf(z2))[0])
}

/** The lower level's prior mean given the angle. */
const lowerMean = (angle: number) => TWO_LEVEL.amplitude * Math.sin(TWO_LEVEL.lobes * angle)

/** The decoder's mean. */
export function decode(z1: number, angle: number): [number, number] {
  const r = TWO_LEVEL.radius + TWO_LEVEL.radial * z1
  return [r * Math.cos(angle), r * Math.sin(angle)]
}

/**
 * Ancestral samples: full samples, the curve the top level traces with z₁ at its prior mean, and samples with the angle
 * fixed (z₂ held, z₁ and the noise redrawn).
 */
export function twoLevelSamples(n: number, fixedAngle: number, seed: number) {
  const g = new Generator(keyFromPath(seed, 0))
  const top = Array.from(toFlat(g.normal([n])))
  const e1 = Array.from(toFlat(g.normal([n])))
  const e0 = Array.from(toFlat(g.normal([n, 2])))
  const full = top.map((z2, i) => {
    const a = angleOf(z2)
    const [px, py] = decode(lowerMean(a) + TWO_LEVEL.lowerSd * (e1[i] ?? 0), a)
    return [px + TWO_LEVEL.noise * (e0[2 * i] ?? 0), py + TWO_LEVEL.noise * (e0[2 * i + 1] ?? 0)]
  })
  const g2 = new Generator(keyFromPath(seed, 1))
  const f1 = Array.from(toFlat(g2.normal([60])))
  const f0 = Array.from(toFlat(g2.normal([60, 2])))
  const fixed = f1.map((e, i) => {
    const [px, py] = decode(lowerMean(fixedAngle) + TWO_LEVEL.lowerSd * e, fixedAngle)
    return [px + TWO_LEVEL.noise * (f0[2 * i] ?? 0), py + TWO_LEVEL.noise * (f0[2 * i + 1] ?? 0)]
  })
  const coarse = Array.from({ length: 241 }, (_, i) => {
    const a = (2 * Math.PI * i) / 240
    return decode(lowerMean(a), a)
  })
  return { full, fixed, coarse }
}

/** The terms of the hierarchical ELBO at one observation, under the exact top-down posterior. */
export interface LevelTerms {
  readonly logEvidence: number
  /** E_q log p(x | z₁, z₂). */
  readonly reconstruction: number
  /** KL(q(z₂ | x) ‖ p(z₂)). */
  readonly klTop: number
  /** E_q(z₂ | x) KL(q(z₁ | z₂, x) ‖ p(z₁ | z₂)). */
  readonly klLower: number
  /** The ELBO when the top level is collapsed, q(z₂ | x) = p(z₂), with the lower level still exact given z₂. */
  readonly collapsedTop: number
}

const Z2 = Array.from(toFlat(linspace(-4, 4, 1601)))
const Z1 = Array.from(toFlat(linspace(-3, 3, 161)))
const D2 = (Z2[1] ?? 0) - (Z2[0] ?? 0)
const D1 = (Z1[1] ?? 0) - (Z1[0] ?? 0)
const ANGLES = Z2.map(angleOf)
const LOG_TOP = Array.from(toFlat(STD.logProb(Z2)))
const LOG_LOWER = ANGLES.map((a) => Array.from(toFlat(normal(lowerMean(a), TWO_LEVEL.lowerSd).logProb(Z1))))

/**
 * Every term of the two-level ELBO at x, from the exact posterior on a 1601 × 161 grid over (z₂, z₁).
 *
 * @param x - The observation.
 * @returns The log evidence and the terms.
 */
export function levelTerms(x: readonly [number, number]): LevelTerms {
  const s2 = TWO_LEVEL.noise * TWO_LEVEL.noise
  const n2 = Z2.length
  const n1 = Z1.length
  // log p(x | z₁, z₂) and log p(x, z₁, z₂), rows z₂, columns z₁.
  const logLik = new Float64Array(n2 * n1)
  const logJoint = new Float64Array(n2 * n1)
  for (let j = 0; j < n2; j++) {
    const a = ANGLES[j] ?? 0
    const c = Math.cos(a)
    const s = Math.sin(a)
    const lower = LOG_LOWER[j] ?? []
    for (let i = 0; i < n1; i++) {
      const r = TWO_LEVEL.radius + TWO_LEVEL.radial * (Z1[i] ?? 0)
      const d = (x[0] - r * c) ** 2 + (x[1] - r * s) ** 2
      const ll = -LOG_2PI - Math.log(s2) - d / (2 * s2)
      logLik[j * n1 + i] = ll
      logJoint[j * n1 + i] = ll + (lower[i] ?? 0) + (LOG_TOP[j] ?? 0)
    }
  }
  const logZ = Number(toFlat(logsumexp(logJoint))[0])
  const logEvidence = logZ + Math.log(D1 * D2)
  let reconstruction = 0
  let klTop = 0
  let klLower = 0
  let collapsedTop = 0
  for (let j = 0; j < n2; j++) {
    // The conditional p(z₁ | z₂, x) on the grid, its mass, and the row's evidence p(x | z₂).
    let rowMax = -Infinity
    for (let i = 0; i < n1; i++) rowMax = Math.max(rowMax, (logJoint[j * n1 + i] ?? 0) - (LOG_TOP[j] ?? 0))
    let rowSum = 0
    for (let i = 0; i < n1; i++) rowSum += Math.exp((logJoint[j * n1 + i] ?? 0) - (LOG_TOP[j] ?? 0) - rowMax)
    const logRow = rowMax + Math.log(rowSum) + Math.log(D1)
    const pTop = Math.exp((LOG_TOP[j] ?? 0) + logRow - logEvidence) * D2
    let klRow = 0
    let recRow = 0
    const lower = LOG_LOWER[j] ?? []
    for (let i = 0; i < n1; i++) {
      const lp = (logJoint[j * n1 + i] ?? 0) - (LOG_TOP[j] ?? 0) - logRow
      const w = Math.exp(lp) * D1
      if (w <= 0) continue
      klRow += w * (lp - (lower[i] ?? 0))
      recRow += w * (logLik[j * n1 + i] ?? 0)
    }
    reconstruction += pTop * recRow
    klLower += pTop * klRow
    if (pTop > 0) klTop += pTop * (Math.log(pTop / D2) - (LOG_TOP[j] ?? 0))
    // With q(z₂ | x) = p(z₂), the ELBO is E_p(z₂)[log p(x | z₂)].
    collapsedTop += Math.exp(LOG_TOP[j] ?? 0) * D2 * logRow
  }
  return { logEvidence, reconstruction, klTop, klLower, collapsedTop }
}
