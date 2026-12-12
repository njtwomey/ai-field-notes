import { forrester } from 'omai-engine/datasets'
import { item, reshape, tensor, toFlat } from 'omai-engine/tensor'

/**
 * Forrester, Sóbester and Keane's function (6λ − 2)² sin(12λ − 4) on [0, 1], from omai, in the forms the figures of
 * this chapter need: a value at one point, a curve over many points (one batched call), and the objective of omai's
 * Bayesian optimisation loop, which hands it a point as an array of one coordinate.
 */
const F = forrester()

/** The global minimum, −6.0207, and its minimiser λ = 0.7572. */
export const FORRESTER_MIN: number = F.minimum
export const FORRESTER_X_MIN: number = F.minimizers[0][0]

/** The search box [0, 1], as the lower and upper corners the loop reads. */
export const FORRESTER_BOX = { lo: [0], hi: [1] }

/**
 * The Gaussian-process kernel the Bayesian optimisation figures of this chapter use on the Forrester function, given by
 * hand rather than fitted: Matérn 5/2 with length scale 0.2 on [0, 1], kernel variance 40 (the function's values span
 * about −6 to 16) and noise variance 1e-6. With only three initial evaluations a fitted kernel is overconfident and
 * every acquisition stalls in the shallow minimum near λ = 0.14; this one shows the differences between them.
 */
export const FORRESTER_KERNEL = { lengthScales: [0.2], kernelScale: 40, noise: 1e-6 }

/** The function at one point. */
export const forresterAt = (x: number): number => item(F.f(tensor([x])))

/** The function at every point of a grid, in one call. */
export const forresterCurve = (xs: readonly number[]): number[] => toFlat(F.f(reshape(tensor([...xs]), [xs.length, 1])))

/** The function at a point of the loop, which arrives as an array of one coordinate. */
export const forresterOfVector = (x: readonly number[]): number => forresterAt(x[0] ?? 0)

/** The objective for omai's `bayesianOptimisationAlgorithm`. */
export const forresterObjective: (x: readonly number[]) => number = forresterOfVector

/**
 * Forrester's cheap approximation a f(λ) + b (λ − 0.5) − c (omai's low fidelity, defaults a = 0.5, b = 10, c = −5):
 * its value at one point and over a grid, and its minimum and minimiser on [0, 1].
 */
export function forresterLow(constants: { readonly a?: number; readonly b?: number; readonly c?: number } = {}) {
  const L = forrester({ fidelity: 'low', ...constants })
  return {
    at: (x: number): number => item(L.f(tensor([x]))),
    curve: (xs: readonly number[]): number[] => toFlat(L.f(reshape(tensor([...xs]), [xs.length, 1]))),
    minimum: L.minimum,
    minimiser: L.minimizers[0][0],
  }
}
