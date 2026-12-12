import { ndtr } from 'omai-engine/numerics/special'
import { foldIn, scrambledSobol, type Key } from 'omai-engine/random'
import { argmax, toFlat } from 'omai-engine/tensor'
import type { Algorithm } from 'omai-engine/trace'
import { expectedImprovement, gpSurrogate, type GpHyperparameters } from 'omai-engine/tune'

/** A state of {@link constrainedBayesianOptimisation}: the evaluations and both posteriors on the grid. */
export type ConstrainedState = {
  readonly t: number
  readonly x: readonly number[]
  readonly y: readonly number[]
  readonly c: readonly number[]
  readonly mean: readonly number[]
  readonly sd: readonly number[]
  readonly constraintMean: readonly number[]
  readonly constraintSd: readonly number[]
  /** P(c(λ) ≤ τ) under the constraint's posterior. */
  readonly feasibility: readonly number[]
  /** Expected improvement over the best feasible value (null before any feasible evaluation). */
  readonly ei: readonly number[] | null
  /** EI × P(feasible), or P(feasible) alone before any feasible evaluation. */
  readonly acquisition: readonly number[]
  readonly next: number
  readonly nextIndex: number
  readonly feasibleBest: number
  readonly feasibleBestIndex: number
  readonly evaluations: number
}

/**
 * Constrained Bayesian optimisation on [0, 1] (Gardner et al., 2014; Gelbart, Snoek and Adams, 2014), composed for the
 * figure from omai's Gaussian-process surrogate and expected improvement: one process for the objective f and one for
 * the constrained quantity c, each with the given kernel and conditioned on its evaluations less their mean; the next
 * point maximises EI over the best feasible evaluation times the posterior probability that c ≤ τ, or that probability
 * alone while no evaluation is feasible. The initial key draws a scrambled Sobol' design.
 */
export function constrainedBayesianOptimisation(
  evaluate: (x: number) => { readonly value: number; readonly constraint: number },
  options: {
    readonly init: number
    readonly grid: readonly number[]
    readonly threshold: number
    readonly kernel: GpHyperparameters
  },
): Algorithm<ConstrainedState> {
  const { grid, threshold, kernel } = options
  const rows = grid.map((g) => [g])
  const posterior = (x: readonly number[], v: readonly number[]) => {
    const centre = v.reduce((a, b) => a + b, 0) / v.length
    const p = gpSurrogate(
      x.map((u) => [u]),
      v.map((w) => w - centre),
      kernel,
    ).predict(rows)
    return { mean: p.mean.map((m) => m + centre), sd: p.std }
  }
  const propose = (t: number, x: number[], y: number[], c: number[]): ConstrainedState => {
    const f = posterior(x, y)
    const k = posterior(x, c)
    const feasibility = toFlat(ndtr(k.mean.map((m, i) => (threshold - m) / Math.max(k.sd[i], 1e-300))))
    let feasibleBestIndex = -1
    c.forEach((v, i) => {
      if (v <= threshold && (feasibleBestIndex < 0 || y[i] < y[feasibleBestIndex])) feasibleBestIndex = i
    })
    const feasibleBest = feasibleBestIndex >= 0 ? y[feasibleBestIndex] : NaN
    const ei = feasibleBestIndex >= 0 ? toFlat(expectedImprovement(f.mean, f.sd, feasibleBest)) : null
    const acquisition = ei ? ei.map((a, i) => a * feasibility[i]) : feasibility
    const nextIndex = toFlat(argmax(acquisition))[0]
    return {
      t,
      x,
      y,
      c,
      mean: f.mean,
      sd: f.sd,
      constraintMean: k.mean,
      constraintSd: k.sd,
      feasibility,
      ei,
      acquisition,
      next: grid[nextIndex],
      nextIndex,
      feasibleBest,
      feasibleBestIndex,
      evaluations: y.length,
    }
  }
  return {
    name: 'constrained-bayesian-optimisation',
    config: { init: options.init, threshold },
    init: (key: Key) => {
      const x = toFlat(scrambledSobol(foldIn(key, 0), options.init, 1))
      const out = x.map(evaluate)
      return propose(
        0,
        x,
        out.map((o) => o.value),
        out.map((o) => o.constraint),
      )
    },
    step: (s) => {
      const o = evaluate(s.next)
      return propose(s.t + 1, [...s.x, s.next], [...s.y, o.value], [...s.c, o.constraint])
    },
  }
}
