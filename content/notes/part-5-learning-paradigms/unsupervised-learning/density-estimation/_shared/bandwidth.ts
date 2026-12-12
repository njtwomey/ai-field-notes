/**
 * Bandwidth selectors for a univariate Gaussian kernel density estimate that the engine does not have, composed from
 * engine statistics and root finding. `bandwidthSheatherJones` stands in for a missing engine function
 * (OMAI_ENGINE_GAPS.md, density-estimation-1).
 */
import { brentq } from 'omai-engine/numerics/roots'
import { iqr, std } from 'omai-engine/stats'

const SQRT_2PI = Math.sqrt(2 * Math.PI)

/**
 * The double sum over all ordered pairs, the diagonal included, of a derivative of the standard normal density at the
 * scaled differences: Σᵢ Σⱼ φ⁽ʳ⁾((xᵢ − xⱼ)/g) for r = 4 or 6.
 */
function pairSum(x: readonly number[], g: number, order: 4 | 6): number {
  const n = x.length
  const atZero = order === 4 ? 3 : -15
  let sum = 0
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      const u = (x[i] - x[j]) / g
      const u2 = u * u
      if (u2 > 80) continue
      const poly = order === 4 ? u2 * u2 - 6 * u2 + 3 : u2 * u2 * u2 - 15 * u2 * u2 + 45 * u2 - 15
      sum += poly * Math.exp(-u2 / 2)
    }
  }
  return (2 * sum + n * atZero) / SQRT_2PI
}

/** The kernel estimate of ψ₄ = ∫ f⁽⁴⁾ f = R(f″) with pilot bandwidth a. */
export function psi4(x: readonly number[], a: number): number {
  const n = x.length
  return pairSum(x, a, 4) / (n * (n - 1) * a ** 5)
}

/** The kernel estimate of ψ₆ = ∫ f⁽⁶⁾ f = −R(f‴) with pilot bandwidth b. */
export function psi6(x: readonly number[], b: number): number {
  const n = x.length
  return pairSum(x, b, 6) / (n * (n - 1) * b ** 7)
}

/**
 * The Sheather–Jones solve-the-equation bandwidth (R's `bw.SJ(method = 'ste')`, without binning): the root in h of
 * h = [R(K) / (n ψ̂₄(g(h)))]^(1/5), where the pilot bandwidth g(h) = 1.357 [ψ̂₄(a) / −ψ̂₆(b)]^(1/7) h^(5/7) follows h
 * and a, b come from a normal reference.
 *
 * @param x - The sample (at least two distinct values).
 * @returns The bandwidth.
 */
export function bandwidthSheatherJones(x: readonly number[]): number {
  const n = x.length
  const scale = Math.min(std([...x], { ddof: 1 }), iqr([...x]) / 1.349)
  const a = 1.24 * scale * n ** (-1 / 7)
  const b = 1.23 * scale * n ** (-1 / 9)
  const c1 = 1 / (2 * Math.sqrt(Math.PI) * n)
  const alpha = 1.357 * (psi4(x, a) / -psi6(x, b)) ** (1 / 7)
  const gap = (h: number) => (c1 / psi4(x, alpha * h ** (5 / 7))) ** (1 / 5) - h
  let upper = 1.144 * scale * n ** (-1 / 5)
  let lower = 0.1 * upper
  for (let tries = 1; gap(lower) * gap(upper) > 0 && tries < 100; tries++) {
    if (tries % 2) upper *= 1.2
    else lower /= 1.2
  }
  return brentq(gap, lower, upper, { xtol: 0.1 * lower }).root
}
