/**
 * Competing risks for the figures of the survival-learning notes: a two-cause simulator with exponential latent times
 * (omai-engine/random) and the Aalen-Johansen estimate of each cause's cumulative incidence, built on the engine's
 * Kaplan-Meier estimate of all-cause survival (`kaplanMeier`).
 *
 * `cumulativeIncidence` stands in for a missing engine function of that name in omai-engine/survival
 * (OMAI_ENGINE_GAPS.md, survival-and-time-to-event-learning-1).
 */
import { exponential, Generator, keyFromPath } from 'omai-engine/random'
import { kaplanMeier, survivalAt } from 'omai-engine/survival'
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

/**
 * The Aalen-Johansen cumulative incidence of every cause: F_c(t) = sum_{t_j <= t} S(t_j-) d_cj / n_j, with S the
 * all-cause Kaplan-Meier survival (omai's `kaplanMeier` with any event counted), n_j the number at risk and d_cj the
 * events of cause c at t_j. The incidences and S(t) add up to 1 at every time.
 */
export function cumulativeIncidence(
  sample: CompetingSample,
  causes: number,
): { time: number[]; incidence: number[][]; survival: number[] } {
  const anyEvent = sample.cause.map((c) => (c > 0 ? 1 : 0))
  const km = kaplanMeier(sample.time, anyEvent)
  const order = sample.time.map((_, i) => i).sort((a, b) => (sample.time[a] ?? 0) - (sample.time[b] ?? 0))
  const time: number[] = []
  const incidence: number[][] = Array.from({ length: causes }, () => [])
  const survival: number[] = []
  const running = new Array<number>(causes).fill(0)
  let atRisk = order.length
  let k = 0
  while (k < order.length) {
    const t = sample.time[order[k] ?? 0] ?? 0
    const d = new Array<number>(causes).fill(0)
    let j = k
    while (j < order.length && sample.time[order[j] ?? 0] === t) {
      const c = sample.cause[order[j] ?? 0] ?? 0
      if (c > 0) d[c - 1] = (d[c - 1] ?? 0) + 1
      j++
    }
    if (d.some((v) => v > 0)) {
      // S(t_j-): the all-cause survival just before t_j.
      const before = survivalAt(km, t - 1e-12)
      for (let c = 0; c < causes; c++) running[c] = (running[c] ?? 0) + (before * (d[c] ?? 0)) / atRisk
      time.push(t)
      running.forEach((v, c) => incidence[c]?.push(v))
      survival.push(survivalAt(km, t))
    }
    atRisk -= j - k
    k = j
  }
  return { time, incidence, survival }
}

/** One minus the Kaplan-Meier curve of one cause with every other cause treated as censoring (the biased estimate). */
export function naiveIncidence(sample: CompetingSample, cause: number): { time: number[]; incidence: number[] } {
  const km = kaplanMeier(
    sample.time,
    sample.cause.map((c) => (c === cause ? 1 : 0)),
  )
  return { time: [...km.time], incidence: km.survival.map((s) => 1 - s) }
}
