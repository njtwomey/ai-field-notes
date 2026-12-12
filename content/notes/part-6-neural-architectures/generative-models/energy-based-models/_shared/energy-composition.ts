/**
 * The composition figure's two experts on the plane and the energies made from them. Expert A is an equal mixture of
 * two isotropic Gaussians (standard deviation SIGMA_A) and expert B one isotropic Gaussian (standard deviation
 * SIGMA_B); both energies are normalised negative log densities, so Z_A = Z_B = 1. The composed energies are
 *
 * - conjunction (AND): E_A + w E_B, the product p_A p_B^w;
 * - negation (NOT): E_A − w E_B, the ratio p_A / p_B^w, normalisable while w < SIGMA_B² / SIGMA_A²;
 * - disjunction (OR): −log(e^(−E_A) + w e^(−E_B)), the mixture p_A + w p_B.
 *
 * Each returns the energy and its gradient, so Langevin dynamics (omai-engine's ulaKernel) can sample it.
 */
import { logAddExp } from 'omai-engine/base'
import { linspace, toFlat } from 'omai-engine/tensor'

export type Vec = [number, number]
export type Operation = 'and' | 'not' | 'or'

/** Where the experts sit: the two modes of A and the centre of B. */
export interface Experts {
  readonly modes: readonly [Vec, Vec]
  readonly centre: Vec
}

/** An energy and its gradient at one point. */
export interface EnergyPoint {
  readonly e: number
  readonly gx: number
  readonly gy: number
}

export const SIGMA_A = 0.6
export const SIGMA_B = 1
/** The largest negation weight with a normalisable result: the quadratic growth of E_A must beat that of w E_B. */
export const NEGATION_LIMIT = (SIGMA_B * SIGMA_B) / (SIGMA_A * SIGMA_A)
/** Half-width of the plotted square. */
export const BOX = 3.5

const LOG_2PI = Math.log(2 * Math.PI)

/** Expert A: −log(½ N(x; m₁, σ²I) + ½ N(x; m₂, σ²I)) and its gradient. */
export function expertA(x: number, y: number, modes: readonly [Vec, Vec]): EnergyPoint {
  const s2 = SIGMA_A * SIGMA_A
  const [m1, m2] = modes
  const a = -((x - m1[0]) ** 2 + (y - m1[1]) ** 2) / (2 * s2)
  const b = -((x - m2[0]) ** 2 + (y - m2[1]) ** 2) / (2 * s2)
  const l = logAddExp(a, b)
  // Responsibilities of the two components at (x, y).
  const r1 = Math.exp(a - l)
  const r2 = Math.exp(b - l)
  return {
    e: -(l + Math.log(0.5) - LOG_2PI - Math.log(s2)),
    gx: (r1 * (x - m1[0]) + r2 * (x - m2[0])) / s2,
    gy: (r1 * (y - m1[1]) + r2 * (y - m2[1])) / s2,
  }
}

/** Expert B: −log N(x; c, σ²I) and its gradient. */
export function expertB(x: number, y: number, centre: Vec): EnergyPoint {
  const s2 = SIGMA_B * SIGMA_B
  const dx = x - centre[0]
  const dy = y - centre[1]
  return { e: (dx * dx + dy * dy) / (2 * s2) + LOG_2PI + Math.log(s2), gx: dx / s2, gy: dy / s2 }
}

/** The composed energy of the operation with weight w on expert B, and its gradient. */
export function composedEnergy(op: Operation, w: number, experts: Experts, x: number, y: number): EnergyPoint {
  const A = expertA(x, y, experts.modes)
  const B = expertB(x, y, experts.centre)
  if (op === 'and') return { e: A.e + w * B.e, gx: A.gx + w * B.gx, gy: A.gy + w * B.gy }
  if (op === 'not') return { e: A.e - w * B.e, gx: A.gx - w * B.gx, gy: A.gy - w * B.gy }
  if (w <= 0) return A
  // OR: E = −log(e^(−E_A) + e^(log w − E_B)); the gradient weights each expert's by its share of the sum.
  const a = -A.e
  const b = Math.log(w) - B.e
  const l = logAddExp(a, b)
  const ra = Math.exp(a - l)
  const rb = Math.exp(b - l)
  return { e: -l, gx: ra * A.gx + rb * B.gx, gy: ra * A.gy + rb * B.gy }
}

/** The plotting grid: AXIS on both coordinates. */
export const AXIS = toFlat(linspace(-BOX, BOX, 81))
// A wider, coarser grid for the exact moments, so mass pushed out of the plotted square by a negation is counted.
const WIDE = toFlat(linspace(-12, 12, 193))

/**
 * A density proportional to exp(−energy) on the plotting grid, as rows (row i at y = AXIS[i], row 0 at the bottom as
 * omai-render's heatmap draws it), normalised to integrate to one over the square.
 */
export function densityGrid(energy: (x: number, y: number) => number): number[][] {
  const e = AXIS.map((y) => AXIS.map((x) => energy(x, y)))
  const lo = Math.min(...e.map((row) => Math.min(...row)))
  const p = e.map((row) => row.map((v) => Math.exp(-(v - lo))))
  const cell = (AXIS[1] - AXIS[0]) ** 2
  const z = p.reduce((s, row) => s + row.reduce((t, v) => t + v, 0), 0) * cell
  return p.map((row) => row.map((v) => v / z))
}

/** The exact mean of the composed density, by quadrature on a wide grid. */
export function exactMean(op: Operation, w: number, experts: Experts): Vec {
  let lo = Infinity
  const e: number[] = []
  for (const y of WIDE)
    for (const x of WIDE) {
      const v = composedEnergy(op, w, experts, x, y).e
      e.push(v)
      if (v < lo) lo = v
    }
  let z = 0
  let mx = 0
  let my = 0
  let k = 0
  for (const y of WIDE)
    for (const x of WIDE) {
      const p = Math.exp(-(e[k++] - lo))
      z += p
      mx += p * x
      my += p * y
    }
  return [mx / z, my / z]
}
