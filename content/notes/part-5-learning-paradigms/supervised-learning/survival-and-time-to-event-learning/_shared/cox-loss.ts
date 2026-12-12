/**
 * The negative Cox partial log-likelihood as a function of the risk scores themselves, eta = f(x), rather than of
 * linear coefficients. Gradient-boosted Cox models take its gradient in eta; DeepSurv-style networks put it under a
 * multilayer perceptron and let omai-engine's autodiff carry it back to the weights. Composed from omai-engine tensor
 * ops in the way the engine's `coxProblem` builds its linear version (Breslow's handling of ties).
 *
 * Stands in for a missing engine loss, `coxPartialLikelihoodLoss(eta, time, event)` in omai-engine/losses
 * (OMAI_ENGINE_GAPS.md, survival-and-time-to-event-learning-1).
 */
import { valueAndGrad } from 'omai-engine/autodiff'
import {
  cumsum,
  exp,
  log,
  max,
  mul,
  stopGradient,
  sub,
  sum,
  take,
  tensor,
  toFlat,
  type Value,
} from 'omai-engine/tensor'

/** The sort order and risk-set index of a sample: what the loss needs besides the scores. */
export interface CoxLossPlan {
  /** Subjects in increasing order of time. */
  readonly order: number[]
  /** For each sorted position, the first sorted position with the same time (its risk set starts there). */
  readonly riskStart: number[]
  /** Event flags in sorted order. */
  readonly event: number[]
  readonly events: number
}

/** Sort the sample by time and record where each subject's risk set starts (ties share one risk set). */
export function coxLossPlan(time: readonly number[], event: readonly number[]): CoxLossPlan {
  const order = time.map((_, i) => i).sort((a, b) => (time[a] ?? 0) - (time[b] ?? 0))
  const riskStart: number[] = []
  order.forEach((i, k) => {
    const previous = order[k - 1]
    riskStart.push(k > 0 && previous !== undefined && time[previous] === time[i] ? (riskStart[k - 1] ?? k) : k)
  })
  const ev = order.map((i) => event[i] ?? 0)
  return { order, riskStart, event: ev, events: ev.reduce((a, b) => a + b, 0) }
}

/**
 * The negative partial log-likelihood per event, -(1/D) sum_i delta_i [eta_i - log sum_{t_j >= t_i} exp(eta_j)],
 * for a score vector eta of length n (a Value, so gradients flow through it).
 */
export function coxLoss(eta: Value, plan: CoxLossPlan): Value {
  const sorted = take(eta, plan.order)
  const shift = stopGradient(max(sorted))
  const centred = sub(sorted, shift)
  const atRisk = take(cumsum(exp(centred), 0, true), plan.riskStart)
  const delta = tensor(plan.event)
  const logLik = sum(mul(delta, sub(centred, log(atRisk))))
  return mul(logLik, -1 / Math.max(1, plan.events))
}

/** The loss and its gradient with respect to the scores, as plain numbers. */
export function coxLossAndGradient(eta: readonly number[], plan: CoxLossPlan): { loss: number; gradient: number[] } {
  const r = valueAndGrad((e: Value) => coxLoss(e, plan))(tensor([...eta]))
  return { loss: toFlat(r.value)[0] ?? Number.NaN, gradient: toFlat(r.grad) }
}

/**
 * Breslow's baseline cumulative hazard for given scores: H0(t) = sum_{t_j <= t} d_j / sum_{t_l >= t_j} exp(eta_l),
 * with the distinct event times. The survival of a subject with score eta is exp(-H0(t) exp(eta)).
 */
export function breslowBaseline(
  eta: readonly number[],
  time: readonly number[],
  event: readonly number[],
): { time: number[]; cumulativeHazard: number[] } {
  const plan = coxLossPlan(time, event)
  const n = plan.order.length
  const tail = new Float64Array(n + 1)
  for (let k = n - 1; k >= 0; k--) tail[k] = (tail[k + 1] ?? 0) + Math.exp(eta[plan.order[k] ?? 0] ?? 0)
  const times: number[] = []
  const cumulative: number[] = []
  let h = 0
  let k = 0
  while (k < n) {
    const t = time[plan.order[k] ?? 0] ?? 0
    let d = 0
    let j = k
    while (j < n && time[plan.order[j] ?? 0] === t) d += plan.event[j++] ?? 0
    if (d > 0) {
      h += d / (tail[k] ?? 1)
      times.push(t)
      cumulative.push(h)
    }
    k = j
  }
  return { time: times, cumulativeHazard: cumulative }
}

/** A step function (right-continuous, 0 before its first time) evaluated at each of the given times. */
export function stepAt(steps: { time: readonly number[]; value: readonly number[] }, at: readonly number[]): number[] {
  return at.map((t) => {
    let v = 0
    for (let k = 0; k < steps.time.length && (steps.time[k] ?? Infinity) <= t; k++) v = steps.value[k] ?? v
    return v
  })
}
