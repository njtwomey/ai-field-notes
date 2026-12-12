/**
 * Latent symmetries for the identifiability figure: draws of a factorised two-dimensional latent (standard Gaussian, or
 * uniform with unit variance) and two maps of the latent space, a rotation by a fixed angle and a radial twist that
 * rotates each point by an angle proportional to its radius. For a uniform latent the twist is applied in Gaussianised
 * coordinates (each coordinate sent through its CDF and the standard normal quantile, `ndtr` and `ndtri` from
 * omai-engine), which is the construction behind the impossibility result for unsupervised disentanglement: the twist
 * preserves the latent distribution and mixes the coordinates.
 */
import { ndtr, ndtri } from 'omai-engine/numerics/special'
import { Generator, keyFromPath } from 'omai-engine/random'
import { toFlat } from 'omai-engine/tensor'

export type LatentPrior = 'gaussian' | 'uniform'
export type LatentMap = 'rotation' | 'twist'

/** Half-width of the uniform latent: uniform on [-sqrt 3, sqrt 3] has unit variance. */
export const HALF = Math.sqrt(3)

export interface Cloud {
  readonly x: number[]
  readonly y: number[]
}

/** n draws of the factorised latent (z1, z2). */
export function drawLatents(prior: LatentPrior, n: number, seed: number): Cloud {
  const g = new Generator(keyFromPath(seed, 41, prior === 'gaussian' ? 0 : 1))
  const draw = () => toFlat(prior === 'gaussian' ? g.normal([n]) : g.uniform([n], -HALF, HALF))
  return { x: draw(), y: draw() }
}

function toGaussian(v: number[], prior: LatentPrior): number[] {
  return prior === 'gaussian' ? v : toFlat(ndtri(v.map((a) => (a + HALF) / (2 * HALF))))
}

function fromGaussian(v: number[], prior: LatentPrior): number[] {
  return prior === 'gaussian' ? v : toFlat(ndtr(v)).map((p) => 2 * HALF * p - HALF)
}

function rotate(x: number[], y: number[], angle: (i: number) => number): Cloud {
  const rx: number[] = []
  const ry: number[] = []
  for (let i = 0; i < x.length; i++) {
    const c = Math.cos(angle(i))
    const s = Math.sin(angle(i))
    rx.push(c * x[i] - s * y[i])
    ry.push(s * x[i] + c * y[i])
  }
  return { x: rx, y: ry }
}

/**
 * Apply the map to latent points. The rotation turns every point by `angle`; the twist turns a point at Gaussianised
 * radius r by `angle` times r, so the point at radius 1 turns by `angle` under both maps.
 */
export function applyMap(cloud: Cloud, prior: LatentPrior, map: LatentMap, angle: number): Cloud {
  if (map === 'rotation') return rotate(cloud.x, cloud.y, () => angle)
  const gx = toGaussian(cloud.x, prior)
  const gy = toGaussian(cloud.y, prior)
  const turned = rotate(gx, gy, (i) => angle * Math.hypot(gx[i], gy[i]))
  return { x: fromGaussian(turned.x, prior), y: fromGaussian(turned.y, prior) }
}

/** Whether the map leaves the latent distribution unchanged. */
export function preservesPrior(prior: LatentPrior, map: LatentMap, angle: number): boolean {
  if (prior === 'gaussian' || map === 'twist') return true
  const quarter = angle / (Math.PI / 2)
  return Math.abs(quarter - Math.round(quarter)) < 1e-9
}

/** The level lines z1 = c of the latent, as polylines inside the support. */
export function levelLines(prior: LatentPrior, levels: readonly number[], samples = 80): Cloud[] {
  const top = prior === 'gaussian' ? 3.2 : HALF - 1e-3
  return levels.map((c) => {
    const y = Array.from({ length: samples }, (_, i) => -top + (2 * top * i) / (samples - 1))
    return { x: y.map(() => c), y }
  })
}
