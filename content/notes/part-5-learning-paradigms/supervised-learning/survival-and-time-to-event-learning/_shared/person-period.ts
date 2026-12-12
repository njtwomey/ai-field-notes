/**
 * Discrete-time survival as binary classification: the person-period expansion (Singer and Willett 1993; Brown 1975)
 * and a logistic hazard model fitted to it with omai-engine's `linearModel` (binomial family). Each subject
 * contributes one row per interval it enters; the target is 1 in the interval of its event and 0 before. A subject
 * censored inside an interval keeps that interval's row with target 0 (censoring is treated as happening at the
 * interval's end).
 *
 * `personPeriod` stands in for a missing engine function of that name in omai-engine/survival (OMAI_ENGINE_GAPS.md,
 * survival-and-time-to-event-learning-1).
 */
import { linearModel } from 'omai-engine/linear'

/** One person-period row. */
export interface PersonPeriodRow {
  readonly subject: number
  /** Interval index k, for [breaks[k], breaks[k+1]). */
  readonly interval: number
  /** 1 when the subject's event falls in this interval. */
  readonly y: number
  /** The subject's features (time-fixed here; a time-varying feature would take its value in this interval). */
  readonly x: readonly number[]
}

/** Expand subjects into person-period rows over the intervals [breaks[k], breaks[k+1]). Times past the last break drop out. */
export function personPeriod(
  time: readonly number[],
  event: readonly number[],
  x: readonly (readonly number[])[],
  breaks: readonly number[],
): PersonPeriodRow[] {
  const rows: PersonPeriodRow[] = []
  time.forEach((t, i) => {
    for (let k = 0; k + 1 < breaks.length; k++) {
      const lo = breaks[k] ?? 0
      const hi = breaks[k + 1] ?? Infinity
      if (t < lo) break
      const inside = t < hi
      rows.push({ subject: i, interval: k, y: inside && event[i] === 1 ? 1 : 0, x: x[i] ?? [] })
      if (inside) break
    }
  })
  return rows
}

/** The link of the discrete hazard: logit (logistic hazard) or complementary log-log (grouped proportional hazards). */
export type HazardLink = 'logit' | 'cloglog'

/** A fitted discrete-time hazard model: interval effects alpha_k and feature coefficients beta on the link scale. */
export interface DiscreteHazard {
  readonly link: HazardLink
  readonly alpha: number[]
  readonly beta: number[]
  readonly rows: number
}

/** The inverse link: the hazard from the linear predictor. */
export const inverseLink = (link: HazardLink, v: number) =>
  link === 'logit' ? 1 / (1 + Math.exp(-v)) : 1 - Math.exp(-Math.exp(v))

/**
 * Fit g(h_k(x)) = alpha_k + beta^T x to person-period rows, g the logit or the complementary log-log: one indicator
 * column per interval (no intercept) and the features, by omai's binomial `linearModel` with a small ridge penalty
 * that keeps empty intervals finite.
 */
export function fitDiscreteHazard(
  rows: readonly PersonPeriodRow[],
  intervals: number,
  link: HazardLink = 'logit',
  ridge = 1e-6,
): DiscreteHazard {
  const p = rows[0]?.x.length ?? 0
  const design = rows.map((r) => [...Array.from({ length: intervals }, (_, k) => (k === r.interval ? 1 : 0)), ...r.x])
  const model = linearModel({
    family: 'binomial',
    link,
    alpha: ridge,
    l1Ratio: 0,
    fitIntercept: false,
    maxIter: 200,
  }).fit({
    x: design,
    y: rows.map((r) => r.y),
  })
  const coef = [...model.params.coef]
  return { link, alpha: coef.slice(0, intervals), beta: coef.slice(intervals, intervals + p), rows: rows.length }
}

/** The discrete hazard in every interval and the survival at the end of each, for features x. */
export function hazardAndSurvival(fit: DiscreteHazard, x: readonly number[]): { hazard: number[]; survival: number[] } {
  const lin = fit.beta.reduce((a, b, j) => a + b * (x[j] ?? 0), 0)
  const hazard = fit.alpha.map((a) => inverseLink(fit.link, a + lin))
  let s = 1
  const survival = hazard.map((h) => (s *= 1 - h))
  return { hazard, survival }
}

/** Empirical hazards d_k / n_k per interval (the Kaplan-Meier factors on the interval grid), for comparison. */
export function lifeTable(rows: readonly PersonPeriodRow[], intervals: number): { atRisk: number[]; events: number[] } {
  const atRisk = new Array<number>(intervals).fill(0)
  const events = new Array<number>(intervals).fill(0)
  for (const r of rows) {
    atRisk[r.interval] = (atRisk[r.interval] ?? 0) + 1
    events[r.interval] = (events[r.interval] ?? 0) + r.y
  }
  return { atRisk, events }
}
