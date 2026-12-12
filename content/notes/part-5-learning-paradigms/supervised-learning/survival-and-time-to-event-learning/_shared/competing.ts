/**
 * Competing risks for the figures of the survival-learning notes: a two-cause simulator with exponential latent times
 * (omai-engine/random), its true cumulative incidence, and the biased one-minus-Kaplan-Meier estimate that treats the
 * other cause as censoring. The Aalen-Johansen estimate is omai's `cumulativeIncidence`.
 */
import { exponential, Generator, keyFromPath } from 'omai-engine/random'
import { kaplanMeier } from 'omai-engine/survival'
import { toFlat } from 'omai-engine/tensor'

/** A competing-risks sample: observed times and the cause that ended follow-up (0 = censored). */
export interface CompetingSample {
  readonly time: number[]
  readonly cause: number[]
}

/**
 * n subjects with independent exponential latent times for cause 1 (rate1) and cause 2 (rate2) and an exponential
 * censoring time (censoringRate), observed until the first of the three or the end of follow-up.
 */
export function simulateCompeting(
  n: number,
  rate1: number,
  rate2: number,
  censoringRate: number,
  followUp: number,
  seed: number,
): CompetingSample {
  const g = new Generator(keyFromPath(seed, 19, n))
  const t1 = toFlat(exponential(g.nextKey(), [n], rate1))
  const t2 = rate2 > 0 ? toFlat(exponential(g.nextKey(), [n], rate2)) : new Array<number>(n).fill(Infinity)
  const c =
    censoringRate > 0
      ? toFlat(exponential(g.nextKey(), [n], censoringRate)).map((v) => Math.min(v, followUp))
      : new Array<number>(n).fill(followUp)
  const time: number[] = []
  const cause: number[] = []
  for (let i = 0; i < n; i++) {
    const a = t1[i] ?? Infinity
    const b = t2[i] ?? Infinity
    const ci = c[i] ?? followUp
    const first = Math.min(a, b, ci)
    time.push(first)
    cause.push(first === ci ? 0 : first === a ? 1 : 2)
  }
  return { time, cause }
}

/** The true cumulative incidence of cause 1 under independent exponential causes: rate1 / (rate1 + rate2) (1 - e^-(rate1 + rate2) t). */
export const trueIncidence = (rate1: number, rate2: number, t: number) =>
  (rate1 / (rate1 + rate2)) * (1 - Math.exp(-(rate1 + rate2) * t))

/** One minus the Kaplan-Meier curve of one cause with every other cause treated as censoring (the biased estimate). */
export function naiveIncidence(sample: CompetingSample, cause: number): { time: number[]; incidence: number[] } {
  const km = kaplanMeier(
    sample.time,
    sample.cause.map((c) => (c === cause ? 1 : 0)),
  )
  return { time: [...km.time], incidence: km.survival.map((s) => 1 - s) }
}
