/**
 * A learned pair potential for a Lennard-Jones dimer, the figure of the machine-learned interatomic potentials note.
 *
 * The model is the radial part of SchNet-style potentials in its simplest form: the pair energy is a linear
 * combination of K Gaussian radial basis functions of the inverse distance 1/r, each multiplied by a cosine cut-off
 * that takes the energy and its slope smoothly to zero at r_c. The force is minus the derivative of the same
 * expansion, so energy and force labels both enter one linear least-squares problem (solved by omai-engine's
 * `lstsq`), with a small ridge penalty on the weights.
 */

import { lstsq } from 'omai-engine/numerics/linalg'
import { toFlat } from 'omai-engine/tensor'

/** The cut-off radius r_c (in units of the Lennard-Jones length sigma). */
export const CUTOFF = 2.5
/** The smallest distance the basis covers and the figure shows. */
export const R_MIN = 1.0
/** Number of radial basis functions. */
export const N_BASIS = 12
/** Ridge penalty on the weights. */
const RIDGE = 1e-4

const lj = (r: number) => 4 * (r ** -12 - r ** -6)
const SHIFT = lj(CUTOFF)

/** The truncated and shifted Lennard-Jones energy in units of epsilon: 4 (r^-12 - r^-6) - E(r_c) for r < r_c, else 0. */
export function ljEnergy(r: number): number {
  return r < CUTOFF ? lj(r) - SHIFT : 0
}

/** The Lennard-Jones force along the bond, -dE/dr = 24 (2 r^-13 - r^-7) (positive pushes the atoms apart). */
export function ljForce(r: number): number {
  return r < CUTOFF ? 24 * (2 * r ** -13 - r ** -7) : 0
}

const S_LO = 1 / CUTOFF
const S_HI = 1 / R_MIN
const CENTRES = Array.from({ length: N_BASIS }, (_, k) => S_LO + ((S_HI - S_LO) * k) / (N_BASIS - 1))
const WIDTH = (S_HI - S_LO) / (N_BASIS - 1)

const cutoff = (r: number) => (r < CUTOFF ? 0.5 * (Math.cos((Math.PI * r) / CUTOFF) + 1) : 0)
const cutoffSlope = (r: number) => (r < CUTOFF ? ((-0.5 * Math.PI) / CUTOFF) * Math.sin((Math.PI * r) / CUTOFF) : 0)

/** The K basis values phi_k(r) = exp(-(1/r - mu_k)^2 / (2 w^2)) f_c(r) and their derivatives d phi_k / dr. */
export function basis(r: number): { value: number[]; slope: number[] } {
  const s = 1 / r
  const ds = -1 / (r * r)
  const fc = cutoff(r)
  const dfc = cutoffSlope(r)
  const value: number[] = []
  const slope: number[] = []
  for (const mu of CENTRES) {
    const g = Math.exp(-0.5 * ((s - mu) / WIDTH) ** 2)
    const dg = (-(s - mu) / (WIDTH * WIDTH)) * g * ds
    value.push(g * fc)
    slope.push(dg * fc + g * dfc)
  }
  return { value, slope }
}

/**
 * Fit the weights to energies, and to forces when `useForces` is set, at the training distances.
 *
 * @param distances - Training distances r_i.
 * @param useForces - Also match the force -dE/dr at each distance.
 * @returns The K weights.
 */
export function fitPairPotential(distances: readonly number[], useForces: boolean): number[] {
  const rows: number[][] = []
  const targets: number[] = []
  for (const r of distances) {
    const { value, slope } = basis(r)
    rows.push(value)
    targets.push(ljEnergy(r))
    if (useForces) {
      rows.push(slope.map((d) => -d))
      targets.push(ljForce(r))
    }
  }
  for (let k = 0; k < N_BASIS; k++) {
    const row = new Array<number>(N_BASIS).fill(0)
    row[k] = Math.sqrt(RIDGE)
    rows.push(row)
    targets.push(0)
  }
  return Array.from(toFlat(lstsq(rows, targets)))
}

/** The learned energy and force at distance r. */
export function predictPair(weights: readonly number[], r: number): { energy: number; force: number } {
  const { value, slope } = basis(r)
  let energy = 0
  let force = 0
  for (let k = 0; k < N_BASIS; k++) {
    energy += (weights[k] ?? 0) * (value[k] ?? 0)
    force -= (weights[k] ?? 0) * (slope[k] ?? 0)
  }
  return { energy, force }
}

/** Root-mean-square energy and force errors of the learned pair potential on a grid of distances. */
export function pairErrors(weights: readonly number[], grid: readonly number[]): { energy: number; force: number } {
  let se = 0
  let sf = 0
  for (const r of grid) {
    const p = predictPair(weights, r)
    se += (p.energy - ljEnergy(r)) ** 2
    sf += (p.force - ljForce(r)) ** 2
  }
  return { energy: Math.sqrt(se / grid.length), force: Math.sqrt(sf / grid.length) }
}
