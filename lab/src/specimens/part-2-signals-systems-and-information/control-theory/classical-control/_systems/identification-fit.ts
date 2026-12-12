/**
 * The system-identification study behind the specimen (run in its worker): a known second-order discrete system driven
 * by a random ±1 input with equation, coloured or output noise, identified by omai-engine's `arx` (with AIC over the
 * orders), ARMAX by the prediction-error method (`gaussNewtonAlgorithm` on the one-step prediction errors, stepped with
 * `iterate` so every iteration's loss is kept) and `n4sid` (order at the largest gap of the singular values). Plain
 * arrays in and out, so the result crosses the worker boundary.
 */
import { arx, n4sid } from 'omai-engine/dynamics'
import { gaussNewtonAlgorithm } from 'omai-engine/optim'
import { keyFromPath, normal } from 'omai-engine/random'
import { lfilter } from 'omai-engine/signal'
import { type Lti, poles, ss, step, tf } from 'omai-engine/systems'
import { add, mul, sliceAxis, stack, sub, sum, tensor, toFlat, type Value } from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'

/** The true system G = B/A with noise model C/A (coefficients in powers of q⁻¹). */
export const A_TRUE = [1, -1.5, 0.7]
export const B_TRUE = [0, 1, 0.5]
export const C_TRUE = [1, 0.6, 0.3]

export type Noise = 'equation' | 'coloured' | 'output'

export interface IdInput {
  readonly noise: Noise
  readonly sigma: number
  readonly samples: number
  readonly seed: number
  readonly order: number
  readonly horizon: number
  readonly pemSteps: number
}

/** An identified model: its step response (samples 0 … 40) and poles. */
export interface IdModel {
  readonly step: number[]
  readonly poles: { readonly re: number[]; readonly im: number[] }
}

export interface IdResult {
  readonly input: IdInput
  readonly truth: IdModel
  readonly arx: (IdModel & { readonly loss: number }) | null
  readonly pem: (IdModel & { readonly loss: number }) | null
  readonly sub: (IdModel & { readonly order: number }) | null
  /** AIC of ARX for orders 1 … 6. */
  readonly selection: { readonly order: number; readonly aic: number }[]
  /** N4SID's singular values (empty when it failed). */
  readonly sv: number[]
  /** The mean squared prediction error of ARMAX at the ARX start and after each Gauss–Newton iteration. */
  readonly pemLoss: number[]
}

const STEP_SAMPLES = 41

const modelOf = (sys: Lti): IdModel => {
  const p = poles(sys)
  return { step: toFlat(step(sys, { n: STEP_SAMPLES }).y), poles: { re: [...p.re], im: [...p.im] } }
}

/** B(q⁻¹)/A(q⁻¹) with B delayed by nk as a discrete transfer function (equal-length coefficient lists in powers of z⁻¹). */
function polynomialSystem(a: readonly number[], b: readonly number[], nk = 1): Lti {
  const num = [...new Array<number>(nk).fill(0), ...b]
  const den = [1, ...a]
  const n = Math.max(num.length, den.length)
  const pad = (v: number[]) => [...v, ...new Array<number>(n - v.length).fill(0)]
  return tf(pad(num), pad(den), { dt: 1 })
}

/** The ARMAX one-step prediction errors e_t = A(q)y_t − B(q)u_{t−1} − (C(q) − 1)e_t as a function of θ = (a, b, c). */
function armaxErrors(y: readonly number[], u: readonly number[], na: number, nb: number, nc: number, nk = 1) {
  const t0 = Math.max(na, nk + nb - 1, nc)
  return (theta: Value): Value => {
    const a = sliceAxis(theta, 0, 0, na)
    const b = sliceAxis(theta, 0, na, na + nb)
    const c = sliceAxis(theta, 0, na + nb, na + nb + nc)
    const es: Value[] = []
    for (let t = t0; t < y.length; t++) {
      const yl = Array.from({ length: na }, (_, i) => y[t - 1 - i] ?? 0)
      const ul = Array.from({ length: nb }, (_, j) => u[t - nk - j] ?? 0)
      let e = sub(add(tensor(y[t] ?? 0), sum(mul(a, yl))), sum(mul(b, ul)))
      if (nc > 0) {
        const past = Array.from({ length: nc }, (_, k) => es[es.length - 1 - k] ?? tensor(0))
        e = sub(e, sum(mul(c, stack(past))))
      }
      es.push(e)
    }
    return stack(es)
  }
}

const mean = (v: readonly number[]) => v.reduce((s, x) => s + x, 0) / Math.max(1, v.length)

export function identify(input: IdInput, progress: (fraction: number) => void = () => {}): IdResult {
  const { noise, sigma, samples, seed, order, horizon, pemSteps } = input
  const u = toFlat(normal(keyFromPath(seed, 'sysid', 'u'), [samples])).map((v) => (v >= 0 ? 1 : -1))
  const e = toFlat(normal(keyFromPath(seed, 'sysid', 'e'), [samples])).map((v) => sigma * v)
  const clean = toFlat(lfilter(B_TRUE, A_TRUE, u))
  const v =
    noise === 'equation'
      ? toFlat(lfilter([1], A_TRUE, e))
      : noise === 'coloured'
        ? toFlat(lfilter(C_TRUE, A_TRUE, e))
        : e
  const y = clean.map((c, i) => c + (v[i] ?? 0))
  const truth = modelOf(polynomialSystem(A_TRUE.slice(1), B_TRUE.slice(1)))

  // ARX, and its Akaike criterion N log(loss) + 2(na + nb) for orders 1 … 6.
  const selection = Array.from({ length: 6 }, (_, k) => {
    const fit = arx(y, u, { na: k + 1, nb: k + 1 })
    const loss = mean(fit.residuals.map((r) => r * r))
    return { order: k + 1, aic: fit.residuals.length * Math.log(loss) + 2 * 2 * (k + 1) }
  })
  let arxModel: IdResult['arx'] = null
  let pem: IdResult['pem'] = null
  let pemLoss: number[] = []
  try {
    const fit = arx(y, u, { na: order, nb: order })
    arxModel = { ...modelOf(polynomialSystem(fit.a, fit.b)), loss: mean(fit.residuals.map((r) => r * r)) }
    progress(0.1)
    // ARMAX by damped Gauss–Newton from the ARX estimate with C = 1.
    const m = samples - order
    const theta0 = [...fit.a, ...fit.b, ...new Array<number>(order).fill(0)]
    const states: { x: Float64Array; value: number }[] = []
    for (const s of iterate(gaussNewtonAlgorithm(armaxErrors(y, u, order, order, order), theta0), {
      maxSteps: pemSteps,
    })) {
      states.push({ x: s.state.x, value: s.state.value })
      progress(0.1 + (0.8 * states.length) / (pemSteps + 1))
    }
    pemLoss = states.map((s) => (2 * s.value) / m)
    const theta = Array.from(states[states.length - 1]?.x ?? theta0)
    pem = {
      ...modelOf(polynomialSystem(theta.slice(0, order), theta.slice(order, 2 * order))),
      loss: pemLoss[pemLoss.length - 1] ?? Number.NaN,
    }
  } catch {
    // Too few samples for this order: no ARX or ARMAX fit.
  }
  // N4SID: the singular values first, then the order at their largest log gap (below the horizon).
  let sub: IdResult['sub'] = null
  let sv: number[] = []
  try {
    const first = n4sid(y, u, { order: 1, blockRows: horizon })
    sv = first.singularValues
    const floor = 1e-12 * (sv[0] ?? 1)
    let best = Number.NEGATIVE_INFINITY
    let n = 1
    for (let k = 1; k <= Math.min(horizon - 1, sv.length - 1); k++) {
      const gap = Math.log(Math.max(sv[k - 1] ?? 0, floor)) - Math.log(Math.max(sv[k] ?? 0, floor))
      if (gap > best) {
        best = gap
        n = k
      }
    }
    const est = n === 1 ? first : n4sid(y, u, { order: n, blockRows: horizon })
    sub = { ...modelOf(ss(est.A, est.B, est.C, est.D, { dt: 1 })), order: n }
  } catch {
    sub = null
  }
  progress(1)
  return { input, truth, arx: arxModel, pem, sub, selection, sv, pemLoss }
}
