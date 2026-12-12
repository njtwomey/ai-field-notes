/**
 * Simulated cohorts with known truth for the figures of the survival-learning notes. Event times are Weibull with a
 * shape and scale that depend on two features, drawn by omai-engine's `weibull`; censoring times are exponential
 * (omai-engine/random) and capped at the end of follow-up. Every cohort carries its true survival function, so a
 * figure can draw the truth beside a fitted model.
 */
import { weibull } from 'omai-engine/dists'
import { exponential, Generator, keyFromPath } from 'omai-engine/random'
import { toFlat } from 'omai-engine/tensor'

/**
 * How the two features act on the event time.
 * - `proportional`: log hazard ratio 1.0 x1 + 0.5 x2, Weibull shape 1.5 (Cox is right).
 * - `crossing`: shape exp(1.1 x1) and log hazard ratio 0.8 x2; subjects with different x1 have crossing curves.
 * - `u-shaped`: log hazard ratio 1.5 x1^2 + 0.5 x2 (the effect of x1 is a U).
 * - `interaction`: log hazard ratio 1.5 x1 x2 (neither feature has a main effect).
 */
export type Scenario = 'proportional' | 'crossing' | 'u-shaped' | 'interaction'

/** Weibull scale of the baseline (x = 0), in years. */
export const BASE_SCALE = 5
/** End of follow-up: every subject still event-free at this time is censored. */
export const FOLLOW_UP = 15

/** The Weibull shape and log hazard ratio of a subject under a scenario. */
export function law(scenario: Scenario, x: readonly number[]): { shape: number; logHazardRatio: number } {
  const x1 = x[0] ?? 0
  const x2 = x[1] ?? 0
  switch (scenario) {
    case 'proportional':
      return { shape: 1.5, logHazardRatio: 1.0 * x1 + 0.5 * x2 }
    case 'crossing':
      return { shape: Math.exp(1.1 * x1), logHazardRatio: 0.8 * x2 }
    case 'u-shaped':
      return { shape: 1.5, logHazardRatio: 1.5 * x1 * x1 + 0.5 * x2 }
    case 'interaction':
      return { shape: 1.5, logHazardRatio: 1.5 * x1 * x2 }
  }
}

/**
 * The Weibull scale that gives hazard ratio exp(logHazardRatio) against the baseline of the same shape:
 * S(t | x) = exp(-(t / BASE_SCALE)^k e^eta), so the scale is BASE_SCALE e^(-eta / k).
 */
const scaleOf = (shape: number, logHazardRatio: number) => BASE_SCALE * Math.exp(-logHazardRatio / shape)

/** The true survival function of a subject with features x at the given times. */
export function trueSurvival(scenario: Scenario, x: readonly number[], times: readonly number[]): number[] {
  const { shape, logHazardRatio } = law(scenario, x)
  return toFlat(weibull(shape, scaleOf(shape, logHazardRatio)).sf([...times]))
}

/** A simulated cohort: features, observed times, event flags and the latent event times. */
export interface Cohort {
  readonly x: number[][]
  readonly time: number[]
  readonly event: number[]
  readonly latent: number[]
}

/** Options of {@link simulateCohort}. */
export interface CohortOptions {
  readonly n: number
  readonly scenario: Scenario
  /** Rate of the exponential censoring time (per year); 0 censors only at the end of follow-up. */
  readonly censoringRate: number
  readonly seed: number
  /** Features are uniform on [-range, range] (default 1). */
  readonly range?: number
}

/** Draw a cohort: two uniform features, Weibull event times from {@link law}, exponential censoring capped at FOLLOW_UP. */
export function simulateCohort({ n, scenario, censoringRate, seed, range = 1 }: CohortOptions): Cohort {
  const g = new Generator(keyFromPath(seed, 7, n))
  const u = toFlat(g.uniform([n, 2], -range, range))
  const x = Array.from({ length: n }, (_, i) => [u[2 * i] ?? 0, u[2 * i + 1] ?? 0])
  const laws = x.map((row) => law(scenario, row))
  const latent = toFlat(
    weibull(
      laws.map((l) => l.shape),
      laws.map((l) => scaleOf(l.shape, l.logHazardRatio)),
    ).sample(g.nextKey()),
  )
  const censor =
    censoringRate > 0
      ? toFlat(exponential(g.nextKey(), [n], censoringRate)).map((c) => Math.min(c, FOLLOW_UP))
      : new Array<number>(n).fill(FOLLOW_UP)
  const time = latent.map((t, i) => Math.min(t, censor[i] ?? FOLLOW_UP))
  const event = latent.map((t, i) => (t <= (censor[i] ?? FOLLOW_UP) ? 1 : 0))
  return { x, time, event, latent }
}
