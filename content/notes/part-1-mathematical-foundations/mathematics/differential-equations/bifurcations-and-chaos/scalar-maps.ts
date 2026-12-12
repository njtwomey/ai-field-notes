/**
 * Maps of the line for the bifurcation figure, as closed forms on plain numbers: the logistic, sine and tent families
 * with their derivatives, and the loops the figure runs on every drag of r (orbit, cobweb, the bifurcation sweep and
 * Lyapunov exponents). omai-engine's maps are tensor-valued and about 45 times slower per iterate (and `lyapunovExponents`
 * about 360 times, by forward-mode autodiff per step), too slow for a drag; its gap list (P-1, DY-2) asks for a scalar
 * path and `sineMap`. Until then these loops stay here.
 */

/** A map of the line with its derivative. */
export type ScalarMap = { f: (x: number) => number; derivative: (x: number) => number }

/** The logistic map x ↦ r x (1 − x). */
export const logisticMap = (r: number): ScalarMap => ({ f: (x) => r * x * (1 - x), derivative: (x) => r * (1 - 2 * x) })

/** The sine map x ↦ r sin(πx). */
export const sineMap = (r: number): ScalarMap => ({
  f: (x) => r * Math.sin(Math.PI * x),
  derivative: (x) => r * Math.PI * Math.cos(Math.PI * x),
})

/** The tent map x ↦ μ min(x, 1 − x); its slope jumps from μ to −μ at x = 1/2. */
export const tentMap = (mu: number): ScalarMap => ({
  f: (x) => mu * Math.min(x, 1 - x),
  derivative: (x) => (x < 0.5 ? mu : -mu),
})

/** `n` iterates x_k, …, x_{k+n−1} after discarding the first k = `discard`; shorter if the orbit diverges. */
export function orbit(map: ScalarMap, x0: number, n: number, discard = 0): number[] {
  let x = x0
  for (let k = 0; k < discard && Number.isFinite(x); k++) x = map.f(x)
  const out: number[] = []
  for (let k = 0; k < n && Number.isFinite(x); k++) {
    out.push(x)
    x = map.f(x)
  }
  return out
}

/**
 * The cobweb path from (x₀, 0): up to the graph at (x₀, f(x₀)), across to the diagonal at (f(x₀), f(x₀)), and so on for
 * `n` iterations (2n + 1 vertices unless a value is not finite).
 */
export function cobweb(map: ScalarMap, x0: number, n: number): { x: number[]; y: number[] } {
  const xs = [x0]
  const ys = [0]
  let x = x0
  for (let k = 0; k < n; k++) {
    const y = map.f(x)
    if (!Number.isFinite(y)) break
    xs.push(x, y)
    ys.push(y, y)
    x = y
  }
  return { x: xs, y: ys }
}

/** For each parameter r, `keep` points of the orbit from x₀ after `transient` iterates: parallel arrays of r and x. */
export function bifurcationSweep(
  family: (r: number) => ScalarMap,
  rs: readonly number[],
  { x0, transient, keep }: { x0: number; transient: number; keep: number },
): { r: number[]; x: number[] } {
  const outR: number[] = []
  const outX: number[] = []
  for (const r of rs) {
    const { f } = family(r)
    let x = x0
    for (let k = 0; k < transient && Number.isFinite(x); k++) x = f(x)
    for (let k = 0; k < keep && Number.isFinite(x); k++) {
      outR.push(r)
      outX.push(x)
      x = f(x)
    }
  }
  return { r: outR, x: outX }
}

/**
 * The Lyapunov exponent (1/n) Σ ln|f′(x_k)| over `keep` iterates after `transient` (default 500): the mean rate at
 * which nearby orbits separate, positive for chaos.
 */
export function lyapunovExponent(
  map: ScalarMap,
  x0: number,
  { transient = 500, keep }: { transient?: number; keep: number },
): number {
  let x = x0
  for (let k = 0; k < transient; k++) x = map.f(x)
  let sum = 0
  for (let k = 0; k < keep; k++) {
    sum += Math.log(Math.abs(map.derivative(x)))
    x = map.f(x)
  }
  return sum / keep
}

/** The Lyapunov exponent at each parameter of a family. */
export function lyapunovCurve(
  family: (r: number) => ScalarMap,
  rs: readonly number[],
  options: { x0: number; transient?: number; keep: number },
): number[] {
  return rs.map((r) => lyapunovExponent(family(r), options.x0, options))
}
