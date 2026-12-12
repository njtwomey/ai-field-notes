/**
 * The Johnson–Lindenstrauss bound read backwards: the distortion it guarantees for n points at target dimension k.
 */
import { brentq } from 'omai-engine/numerics/roots'

/** The dimension the bound asks for at distortion ε: 4 ln n / (ε²/2 − ε³/3) (continuous, not floored). */
const need = (n: number, e: number): number => (4 * Math.log(n)) / (e ** 2 / 2 - e ** 3 / 3)

/**
 * The smallest ε in (0, 1) whose bound 4 ln n / (ε²/2 − ε³/3) is at most k, found as the root of the bound minus k. NaN
 * when even ε → 1 needs more than k dimensions (k < 24 ln n); 0 for a single point.
 *
 * @param n - The number of points (n ≥ 1).
 * @param k - The target dimension.
 * @returns The guaranteed relative distortion, or NaN.
 */
export function jlEpsilon(n: number, k: number): number {
  if (n <= 1) return 0
  const lo = 1e-12
  const hi = 1 - 1e-12
  if (need(n, hi) > k) return Number.NaN
  return brentq((e) => need(n, e) - k, lo, hi, { xtol: 1e-14 }).root
}
