import { betainc, betaincinv, lbeta } from 'omai-engine/numerics/special'
import { fminbound } from 'omai-engine/optim'
import { item } from 'omai-engine/tensor'

// The users call betaPdf point by point over a grid for one (a, b), so the log normaliser log B(a, b) is computed once
// per (a, b) rather than once per point (an omai tensor call per point would be far slower on a slider drag).
let normaliser = { a: NaN, b: NaN, logB: NaN }
function logBeta(a: number, b: number): number {
  if (normaliser.a !== a || normaliser.b !== b) normaliser = { a, b, logB: item(lbeta(a, b)) }
  return normaliser.logB
}

/** Beta(a, b) density; handles the boundary so that a U-shaped density does not produce NaN at 0 or 1. */
export function betaPdf(x: number, a: number, b: number): number {
  if (x <= 0 || x >= 1) return 0
  return Math.exp((a - 1) * Math.log(x) + (b - 1) * Math.log(1 - x) - logBeta(a, b))
}

export const betaCdf = (x: number, a: number, b: number) => item(betainc(a, b, x))

export const betaQuantile = (p: number, a: number, b: number) => item(betaincinv(a, b, p))

/**
 * Shortest interval holding mass `level`: minimise q(p + level) − q(p) over the lower-tail mass p ∈ [0, 1 − level]
 * by Brent's bounded method. For a unimodal density the shortest interval is the highest-density interval.
 */
export function betaHpd(a: number, b: number, level: number): [number, number] {
  const width = (p: number) => betaQuantile(p + level, a, b) - betaQuantile(p, a, b)
  const p = fminbound(width, { bounds: [0, 1 - level], tol: 1e-9 }).x
  return [betaQuantile(p, a, b), betaQuantile(p + level, a, b)]
}
