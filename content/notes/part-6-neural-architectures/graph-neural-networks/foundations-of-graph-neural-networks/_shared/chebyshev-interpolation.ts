/**
 * Chebyshev interpolation at the nodes of the first kind (numpy's `chebinterpolate`): the degree-K polynomial
 * through f at the K + 1 roots of T_{K+1} mapped to the domain, as coefficients of T_0, …, T_K in the variable rescaled
 * to [−1, 1]. Composed from engine calls (the nodes, the Chebyshev–Vandermonde matrix and a dense solve); omai's own
 * `chebyshevCoefficients` interpolates at the second-kind points, a different polynomial (gap GR-1).
 */
import { chebyshevNodes } from 'omai-engine/numerics/interpolate'
import { solve } from 'omai-engine/numerics/linalg'
import { orthovander } from 'omai-engine/numerics/polynomial'
import { toFlat } from 'omai-engine/tensor'

/** The coefficients θ_0, …, θ_K of the interpolant of f on the domain at the first-kind Chebyshev nodes. */
export function chebyshevInterpolation(
  f: (x: number) => number,
  degree: number,
  domain: readonly [number, number],
): number[] {
  const [a, b] = domain
  const nodes = toFlat(chebyshevNodes(degree + 1, [a, b], 1))
  const t = nodes.map((x) => (2 * x - a - b) / (b - a))
  return toFlat(solve(orthovander('chebyshev', t, degree), nodes.map(f)))
}
