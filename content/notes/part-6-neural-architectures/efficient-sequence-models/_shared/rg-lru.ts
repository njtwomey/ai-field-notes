/**
 * Griffin's real-gated linear recurrent unit (RG-LRU, De et al., 2024), composed from omai-engine tensor calls and the
 * engine's `linearRecurrence` scan (OMAI_ENGINE_GAPS NF-4: the engine has the scan, not the RG-LRU cell).
 */
import { linearRecurrence } from 'omai-engine/nn'
import {
  add,
  exp,
  expm1,
  matmul,
  mul,
  neg,
  sigmoid,
  softplus,
  sqrt,
  type TensorLike,
  type Value,
} from 'omai-engine/tensor'

export type RgLruParams = {
  /** Recurrence-gate weights [D, D] and bias [D]. */
  Wa: TensorLike
  ba: TensorLike
  /** Input-gate weights [D, D] and bias [D]. */
  Wx: TensorLike
  bx: TensorLike
  /** Λ, one per channel: the base decay is a = σ(Λ). */
  Lambda: TensorLike
}

/**
 * The RG-LRU over inputs x_t, [T, D] (time first): r_t = σ(W_a x_t + b_a), i_t = σ(W_x x_t + b_x),
 * a_t = a^(c r_t), h_t = a_t h_{t−1} + √(1 − a_t²) (i_t ⊙ x_t). Returns the states and every gate, each [T, D].
 */
export function rgLru(x: TensorLike, p: RgLruParams, c = 8) {
  const r = sigmoid(add(matmul(x, p.Wa), p.ba))
  const i = sigmoid(add(matmul(x, p.Wx), p.bx))
  // log a = log σ(Λ) = −softplus(−Λ); log a_t = c r_t log a.
  const logDecay = mul(mul(-c, r), softplus(neg(p.Lambda)))
  const decay = exp(logDecay)
  const inputScale = sqrt(neg(expm1(mul(2, logDecay))))
  const outputs: Value = linearRecurrence(decay, mul(inputScale, mul(i, x)))
  return { outputs, decay, recurrenceGate: r, inputGate: i, inputScale }
}

/** The Λ that gives each channel the decay a^c when the recurrence gate is fully open: Λ = logit((a^c)^(1/c)). */
export function rgLruLambda(decayAtC: readonly number[], c = 8): number[] {
  return decayAtC.map((ac) => {
    const a = Math.exp(Math.log(ac) / c)
    return Math.log(a / (1 - a))
  })
}
