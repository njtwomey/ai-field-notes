/**
 * A Gaussian-process emulator of a cheap stand-in simulator, the figure of the surrogate models note.
 *
 * The "simulator" is the steady-state amplitude of a driven, damped harmonic oscillator as a function of the driving
 * frequency (in units of the natural frequency), A(w) = 1 / sqrt((1 - w^2)^2 + (2 zeta w)^2). The emulator is
 * omai-engine's `gpRegression` with a scaled squared-exponential kernel whose length-scale and variance are fitted by
 * the marginal likelihood; designs come from omai-engine's `latinHypercube` and `Generator`.
 */

import { gpRegression } from 'omai-engine/gp'
import { rbfKernel, scaleKernel } from 'omai-engine/kernels'
import { Generator, keyFromPath, latinHypercube } from 'omai-engine/random'
import { item, toFlat } from 'omai-engine/tensor'

/** The frequency range of the experiment, in units of the natural frequency. */
export const OMEGA_RANGE: [number, number] = [0, 3]

/** Steady-state amplitude of x'' + 2 zeta x' + x = cos(w t), per unit forcing. */
export function oscillatorAmplitude(omega: number, zeta: number): number {
  return 1 / Math.sqrt((1 - omega * omega) ** 2 + (2 * zeta * omega) ** 2)
}

export type Design = 'latin' | 'random'

/**
 * An initial design of n runs on the frequency range: a Latin hypercube (one run in each of n equal strata) or n
 * independent uniform draws.
 */
export function initialDesign(n: number, design: Design, seed: number): number[] {
  const [lo, hi] = OMEGA_RANGE
  if (design === 'latin')
    return Array.from(toFlat(latinHypercube(keyFromPath(seed, 1), n, 1)), (u) => lo + (hi - lo) * u)
  const g = new Generator(keyFromPath(seed, 2))
  return Array.from({ length: n }, () => lo + (hi - lo) * item(g.uniform([])))
}

/** The emulator's prediction on a grid and its fitted hyperparameters. */
export interface EmulatorFit {
  readonly mean: number[]
  readonly sd: number[]
  readonly lengthScale: number
  /** Index of the grid point with the largest posterior standard deviation: the next run under uncertainty sampling. */
  readonly next: number
}

/**
 * Fit a GP emulator to the runs and predict on the grid. The noise variance is tiny (the simulator is deterministic),
 * the targets are standardised, and the kernel's two hyperparameters are fitted with three restarts inside [0.05, 20].
 */
export function fitEmulator(xs: readonly number[], ys: readonly number[], grid: readonly number[]): EmulatorFit {
  const fitted = gpRegression
    .with({
      kernel: scaleKernel(rbfKernel({ lengthScale: 0.5 }), 1),
      alpha: 1e-6,
      normalizeY: true,
      restarts: 3,
      bounds: [0.05, 20],
    })
    .fit({ x: xs.map((v) => [v]), y: [...ys] })
  const prediction = fitted.predictWithStd(grid.map((v) => [v]))
  const mean = Array.from(toFlat(prediction.mean))
  const sd = Array.from(toFlat(prediction.std))
  let next = 0
  sd.forEach((s, i) => {
    if (s > (sd[next] ?? 0)) next = i
  })
  // theta is [log length-scale, log output variance] for scaleKernel(rbfKernel()).
  const lengthScale = Math.exp(fitted.params.theta[0] ?? 0)
  return { mean, sd, lengthScale, next }
}
