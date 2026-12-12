/**
 * Collinear regression problems for the ridge, principal-component and partial-least-squares figures. The inputs are
 * Gaussian with covariance Σ = V diag(s) Vᵀ: a random rotation V (the Q factor of a Gaussian matrix, from omai's
 * `qr`) and a chosen spectrum s, so the principal directions and their variances are known exactly. The true
 * coefficients are w = V b, so b sets how much signal lies along each principal direction. Every draw comes from omai
 * keys.
 */
import { qr } from 'omai-engine/numerics/linalg'
import { Generator, keyFromPath } from 'omai-engine/random'
import { matmul, toArray } from 'omai-engine/tensor'

export interface CollinearDesign {
  /** Population variance along each principal direction, decreasing. */
  spectrum: number[]
  /** Principal directions as rows: directions[j] is the j-th column of V. */
  directions: number[][]
  /** The true coefficients w = V b. */
  w: number[]
  /** Signal along each principal direction, b. */
  b: number[]
}

/** A design with the given spectrum and signal b, its rotation drawn from `keyFromPath(seed, 'design')`. */
export function collinearDesign(seed: number, spectrum: number[], b: number[]): CollinearDesign {
  const p = spectrum.length
  const g = new Generator(keyFromPath(seed, 'design'))
  const v = toArray(qr(g.normal([p, p])).q) as number[][]
  const directions = Array.from({ length: p }, (_, j) => v.map((row) => row[j]))
  const w = Array.from({ length: p }, (_, i) => directions.reduce((s, dir, j) => s + b[j] * dir[i], 0))
  return { spectrum, directions, w, b }
}

/** n rows from the design: x = z diag(√s) Vᵀ with z standard normal, y = xᵀw + noise · ε. */
export function collinearSample(
  design: CollinearDesign,
  n: number,
  noise: number,
  seed: number,
  part: number,
): { x: number[][]; y: number[] } {
  const p = design.spectrum.length
  const g = new Generator(keyFromPath(seed, 'rows', part))
  const z = toArray(g.normal([n, p])) as number[][]
  const scaled = z.map((row) => row.map((v, j) => v * Math.sqrt(design.spectrum[j])))
  const x = toArray(matmul(scaled, design.directions)) as number[][]
  const eps = toArray(g.normal([n])) as number[]
  const y = x.map((row, i) => row.reduce((s, v, j) => s + v * design.w[j], 0) + noise * eps[i])
  return { x, y }
}
