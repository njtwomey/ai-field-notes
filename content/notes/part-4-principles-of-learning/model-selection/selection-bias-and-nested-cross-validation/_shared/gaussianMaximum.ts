/**
 * The expected maximum of J independent standard normals, the size of the winner's curse when the best of J equally
 * good candidates is picked by a noisy score. max_j Z_j has distribution function Φ^J, so
 * E max = ∫₀^∞ (1 − Φ(x)^J) dx − ∫₀^∞ Φ(−x)^J dx, integrated by omai's adaptive Gauss–Kronrod quadrature with
 * Φ^J = exp(J log Φ), so that large J loses no precision. It grows like √(2 ln J), which it never exceeds.
 */
import { normal } from 'omai-engine/dists'
import { quad } from 'omai-engine/numerics/quadrature'
import { exp, expm1, item, mul, neg, sub, type Value } from 'omai-engine/tensor'

const STANDARD = normal(0, 1)

/** E max of J ≥ 1 independent standard normals (J need not be an integer): 0 at J = 1, 1/√π at J = 2. */
export function expectedNormalMaximum(J: number): number {
  const mode = Math.sqrt(2 * Math.log(Math.max(J, 2)))
  const f = (x: Value): Value => sub(neg(expm1(mul(STANDARD.logCdf(x), J))), exp(mul(STANDARD.logCdf(neg(x)), J)))
  return item(quad(f, 0, mode + 10, { epsabs: 1e-14, epsrel: 1e-13, points: [mode], limit: 500 }).value)
}
