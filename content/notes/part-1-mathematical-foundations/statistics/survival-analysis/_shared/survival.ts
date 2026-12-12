/**
 * Non-parametric survival estimators and the log-rank test, for the figures in this category, from omai-engine's
 * survival module. Inputs are follow-up times t and event indicators d (1 = event observed, 0 = right-censored).
 */
import { kaplanMeier, logRankTest, nelsonAalen } from 'omai-engine/survival'

export type Step = {
  /** Distinct event time. */
  time: number
  /** Number at risk just before the time. */
  atRisk: number
  /** Number of events at the time. */
  events: number
  /** Kaplan–Meier survival just after the time. */
  surv: number
  /** Greenwood variance of the Kaplan–Meier estimate. */
  variance: number
  /** Nelson–Aalen cumulative hazard just after the time. */
  cumHazard: number
}

export function eventTable(t: number[], d: number[]): Step[] {
  if (!d.some((v) => v === 1)) return []
  const km = kaplanMeier(t, d)
  const na = nelsonAalen(t, d)
  return km.time.map((time, k) => ({
    time,
    atRisk: km.atRisk[k] ?? 0,
    events: km.events[k] ?? 0,
    surv: km.survival[k] ?? 0,
    variance: (km.standardError[k] ?? 0) ** 2,
    cumHazard: na.cumulativeHazard[k] ?? 0,
  }))
}

/** Points tracing a right-continuous step function from (0, 1), ending at tMax. */
export function stepPath(steps: { time: number; value: number }[], tMax: number, start = 1) {
  const x: number[] = [0]
  const y: number[] = [start]
  let last = start
  for (const s of steps) {
    if (s.time > tMax) break
    x.push(s.time, s.time)
    y.push(last, s.value)
    last = s.value
  }
  x.push(tMax)
  y.push(last)
  return { x, y }
}

/** Smallest time at which a survival curve reaches 0.5 or below; null when it never does. */
export function median(steps: { time: number; value: number }[]): number | null {
  return steps.find((s) => s.value <= 0.5)?.time ?? null
}

/**
 * Log-rank test of equal hazards in two groups (g = 1 or 0). Returns observed and expected events in group 1, the
 * hypergeometric variance summed over event times, the chi-squared statistic on one degree of freedom and its p-value.
 */
export function logRank(t: number[], d: number[], g: number[]) {
  const r = logRankTest(t, d, g)
  const one = r.groups.indexOf(1)
  return {
    observed: r.observed[one] ?? 0,
    expected: r.expected[one] ?? 0,
    variance: r.covariance[one * r.groups.length + one] ?? 0,
    chi2: r.statistic,
    pValue: r.pValue,
  }
}
