import { polyadd, polymul, polyroots } from 'omai-engine/numerics/polynomial'
import { toFlat } from 'omai-engine/tensor'

// Stands in for a missing engine function: omai-engine/dynamics/ode has Runge-Kutta stability regions
// (`stabilityRegion`) and the boundary locus of a linear multistep method (`boundaryLocus`), but not the amplification
// of a multistep method over a grid (OMAI_ENGINE_GAPS.md, differential-equations-1).

/**
 * The backward differentiation formulas of order 2 and 3 by their coefficients: on the test equation x' = λx with
 * z = hλ, a step solves (1 − βz) x_{n+1} = Σ_j a_j x_{n+1−j}, so the characteristic polynomial in ζ is
 * (1 − βz) ζ^k − Σ_j a_j ζ^{k−j}.
 */
export const BDF = {
  bdf2: { a: [4 / 3, -1 / 3], beta: 2 / 3 },
  bdf3: { a: [18 / 11, -9 / 11, 2 / 11], beta: 6 / 11 },
} as const

export type BdfMethod = keyof typeof BDF

/**
 * The amplification of a BDF method at z = re + i·im: the largest modulus of the roots of its characteristic
 * polynomial p(ζ), which has complex coefficients. The roots of the real polynomial p·p̄ = (Re p)² + (Im p)² are those
 * of p and their conjugates, so they have the same moduli and `polyroots` (real coefficients) finds them. NaN at the
 * pole z = 1/β, where the leading coefficient vanishes and a root runs off to infinity.
 */
export function bdfAmplification(method: BdfMethod, re: number, im: number): number {
  const { a, beta } = BDF[method]
  const leadRe = 1 - beta * re
  const leadIm = -beta * im
  if (leadRe === 0 && leadIm === 0) return Number.NaN
  // Coefficients lowest degree first: −a_k, …, −a_1, then the leading 1 − βz.
  const pr = [...a.map((v) => -v).reverse(), leadRe]
  const pi = [...a.map(() => 0), leadIm]
  const roots = polyroots(polyadd(polymul(pr, pr), polymul(pi, pi)))
  const rr = toFlat(roots.re)
  const ri = toFlat(roots.im)
  let largest = 0
  for (let k = 0; k < rr.length; k++) largest = Math.max(largest, Math.hypot(rr[k] ?? 0, ri[k] ?? 0))
  return largest
}

/** The amplification of a BDF method on the grid re × im, one row per imaginary part. */
export function bdfRegion(method: BdfMethod, re: readonly number[], im: readonly number[]): number[][] {
  return im.map((y) => re.map((x) => bdfAmplification(method, x, y)))
}
