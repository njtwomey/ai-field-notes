/**
 * The bimodal test density of the density-estimation figures, 0.7 N(0, 1) + 0.3 N(3, 0.5²): a broad mode and a narrow
 * one, so no single bandwidth suits both. The density is the engine's mixture distribution; the sampler is the seeded
 * stream the notes' quoted numbers were computed from.
 */
import { normal } from 'omai-engine/dists'
import { mixture } from 'omai-engine/dists/compose'
import { Generator, keyFromPath } from 'omai-engine/random'
import { trapezoid } from 'omai-engine/numerics/quadrature'
import { item, toFlat } from 'omai-engine/tensor'

const COMPONENTS = [
  { weight: 0.7, mean: 0, sd: 1 },
  { weight: 0.3, mean: 3, sd: 0.5 },
]

/** The plotting window, which holds all but a negligible part of the mass. */
export const DOMAIN: [number, number] = [-4, 5.5]

/** The true density as an engine distribution. */
export const TRUE_DENSITY = mixture(
  { probs: COMPONENTS.map((c) => c.weight) },
  COMPONENTS.map((c) => normal(c.mean, c.sd)),
)

/** The true density at each point. */
export function trueDensityAt(xs: readonly number[]): number[] {
  return Array.from(toFlat(TRUE_DENSITY.prob([...xs])))
}

/** n draws from the mixture, seeded: a component by a uniform draw, then a normal draw from it. */
export function sample(n: number, seed: number): number[] {
  const r = new Generator(keyFromPath(0, seed))
  return Array.from({ length: n }, () => {
    const c = item(r.uniform([])) < COMPONENTS[0].weight ? COMPONENTS[0] : COMPONENTS[1]
    return c.mean + c.sd * item(r.normal([]))
  })
}

/** The integral of a function sampled on an evenly spaced grid, by the trapezoidal rule. */
export function integrate(grid: readonly number[], values: readonly number[]): number {
  return item(trapezoid([...values], { dx: grid[1] - grid[0] }))
}

/** Integrated squared error ∫(f̂ − f)² of an estimate on an evenly spaced grid, given the truth on the same grid. */
export function ise(grid: readonly number[], estimate: readonly number[], truth: readonly number[]): number {
  return integrate(
    grid,
    estimate.map((f, i) => (f - truth[i]) ** 2),
  )
}
