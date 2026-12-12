/**
 * The spreading ring of Lynden-Bell and Pringle (1974), Pringle (1981, eq. 2.13): a ring of mass m at radius R₀ in a
 * Keplerian disc of constant kinematic viscosity ν, with zero torque at the centre. Units: radius x = R/R₀, time
 * τ = 12νt/R₀², surface density in m/(πR₀²), mass in m, angular momentum in m√(GMR₀).
 *
 *   Σ(x, τ) = τ⁻¹ x^{-1/4} exp(−(1 + x²)/τ) I_{1/4}(2x/τ).
 *
 * I_{1/4} is the engine's exponentially scaled modified Bessel function `ive`; the integrals of Σ use the engine's
 * adaptive Gauss–Kronrod (`quad`), with the integrands evaluated at all of a rule's points at once.
 */
import { quad } from 'omai-engine/numerics/quadrature'
import { gamma, gammainc, ive } from 'omai-engine/numerics/special'
import { item, tensor, toFlat, type Value } from 'omai-engine/tensor'

const ORDER = 0.25

/** The limit of z^{-1/4} e^{-z} I_{1/4}(z) at z = 0: 2^{-1/4}/Γ(5/4). */
const AT_ZERO = 2 ** -ORDER / item(gamma(ORDER + 1))

/** z^{-1/4} e^{-z} I_{1/4}(z) for each z ≥ 0: finite at z = 0 and free of overflow. */
export function scaledBesselQuarter(z: readonly number[]): number[] {
  const positive = z.filter((zi) => zi !== 0)
  const scaled = positive.length > 0 ? toFlat(ive(ORDER, tensor(positive))) : []
  let k = 0
  return z.map((zi) => (zi === 0 ? AT_ZERO : zi ** -ORDER * scaled[k++]))
}

/**
 * Σ(x, τ) at each x, in units m/(πR₀²). With I_{1/4}(z) = z^{1/4} e^{z} · scaledBesselQuarter(z) and z = 2x/τ, the
 * exponentials combine into exp(−(1 − x)²/τ) and the powers of x cancel: Σ = 2^{1/4} τ^{-5/4} exp(−(1 − x)²/τ) ·
 * scaled(2x/τ).
 */
export function surfaceDensities(x: readonly number[], tau: number): number[] {
  const scaled = scaledBesselQuarter(x.map((xi) => (2 * xi) / tau))
  return x.map((xi, i) => 2 ** 0.25 * tau ** -1.25 * Math.exp(-((1 - xi) ** 2) / tau) * scaled[i])
}

/** Σ(x, τ) in units m/(πR₀²). */
export const surfaceDensity = (x: number, tau: number) => surfaceDensities([x], tau)[0]

/** dM/dx = 2πR Σ dR/dx in units m/R₀: 2x Σ. */
export const massDensity = (x: number, tau: number) => 2 * x * surfaceDensity(x, tau)

/** dJ/dx, with the Keplerian specific angular momentum √(GMR): 2x^{3/2} Σ in units m√(GMR₀)/R₀. */
export const angularMomentumDensity = (x: number, tau: number) => 2 * x ** 1.5 * surfaceDensity(x, tau)

/** Σ(0, τ) = 2^{1/4} τ^{-5/4} e^{-1/τ} · 2^{-1/4}/Γ(5/4), the surface density at the centre. */
const centralDensity = (tau: number) => 2 ** 0.25 * tau ** -1.25 * Math.exp(-1 / tau) * AT_ZERO

/** The rate of mass flow onto the centre, dM/dτ = (πR₀²/4) Σ(0, τ) in units m (from Ṁ = 3πνΣ at R → 0). */
export const accretionRate = (tau: number) => centralDensity(tau) / 4

/** The outer edge of the integrals: Σ falls as a Gaussian of width √τ beyond the ring, e^{−144} by here. */
const edge = (tau: number) => 1 + 12 * Math.sqrt(tau)

/**
 * ∫ f over [a, b] by Gauss–Kronrod, split at the initial radius when it lies inside (a narrow ring at small τ). f maps
 * the rule's points to the integrand's values there.
 */
function over(f: (x: readonly number[]) => number[], a: number, b: number): number {
  if (!(b > a)) return 0
  const g = (x: Value) => tensor(f(toFlat(x)))
  return item(quad(g, a, b, { points: a < 1 && 1 < b ? [1] : [], epsabs: 1e-12, epsrel: 1e-10 }).value)
}

export type Budget = {
  tau: number
  /** Disc mass inside and outside the radius `split`, by quadrature of 2xΣ. */
  massInside: number
  massOutside: number
  /** Mass that has flowed onto the centre, by quadrature of the inflow rate over [0, τ]. */
  accreted: number
  /** Disc mass from the closed form m·P(1/4, 1/τ), for comparison. */
  discClosedForm: number
  /** Angular momentum inside and outside `split`, by quadrature of 2x^{3/2}Σ. */
  angularInside: number
  angularOutside: number
}

/** The mass and angular-momentum budget at time τ, split at radius x = `split`. */
export function budget(tau: number, split = 1): Budget {
  const top = Math.max(edge(tau), split)
  const m = (x: readonly number[]) => surfaceDensities(x, tau).map((s, i) => 2 * x[i] * s)
  const j = (x: readonly number[]) => surfaceDensities(x, tau).map((s, i) => 2 * x[i] ** 1.5 * s)
  const inflow = (ts: readonly number[]) => ts.map(accretionRate)
  return {
    tau,
    massInside: over(m, 0, split),
    massOutside: over(m, split, top),
    accreted: over(inflow, 0, tau),
    discClosedForm: item(gammainc(ORDER, 1 / tau)),
    angularInside: over(j, 0, split),
    angularOutside: over(j, split, top),
  }
}
