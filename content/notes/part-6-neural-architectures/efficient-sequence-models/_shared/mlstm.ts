/**
 * The mLSTM of xLSTM (Beck et al., 2024) with exponential input gates and its stabiliser, in the recurrent and the
 * parallel form, for one head with scalar gates, time first. Composed from omai-engine tensor calls and the engine's
 * `linearRecurrence` scan (OMAI_ENGINE_GAPS NF-4: the engine has the scan, not the mLSTM cell).
 */
import { linearRecurrence } from 'omai-engine/nn'
import {
  abs,
  add,
  arange,
  concat,
  cumsum,
  div,
  einsum,
  exp,
  expandDims,
  greaterEqual,
  matmul,
  max,
  maximum,
  mul,
  neg,
  sliceAxis,
  softplus,
  sub,
  sum,
  tensor,
  toFlat,
  transpose,
  type TensorLike,
  type Value,
  where,
} from 'omai-engine/tensor'

export type MlstmForget = 'sigmoid' | 'exp'

/** log f_t of the forget gates: log σ(f̃) = −softplus(−f̃), or f̃ itself for an exponential gate. */
const logForgetGates = (fPre: TensorLike, forget: MlstmForget): Value =>
  forget === 'sigmoid' ? neg(softplus(neg(fPre))) : add(fPre, 0)

/**
 * The mLSTM recurrence, stabilised, every step at once: m_t = F_t + max_{s ≤ t}(ĩ_s − F_s) with F_t the cumulative log
 * forget gates, then the memory C_t and normaliser n_t by `linearRecurrence` with the stabilised gates, and
 * h̃_t = C_t q_t / max(|n_tᵀ q_t|, e^(−m_t)).
 *
 * @param q The queries, [T, d_k]; `k` the keys, [T, d_k]; `v` the values, [T, d_v].
 * @param iPre The input-gate pre-activations ĩ_t, [T] (i_t = e^ĩ_t); `fPre` the forget-gate pre-activations, [T].
 * @returns The outputs [T, d_v] and the stabiliser m_t, [T].
 */
export function mlstmRecurrent(
  q: TensorLike,
  k: TensorLike,
  v: TensorLike,
  iPre: TensorLike,
  fPre: TensorLike,
  forget: MlstmForget = 'sigmoid',
) {
  const logF = logForgetGates(fPre, forget)
  const F = cumsum(logF)
  // The running maximum of ĩ_s − F_s (a max-plus scan), one pass over T numbers.
  const gap = toFlat(sub(iPre, F))
  let best = Number.NEGATIVE_INFINITY
  const m = add(F, tensor(gap.map((x) => (best = Math.max(best, x)))))
  // m_{t−1}, with m_0 := m_1 − log f_1 so that f'_1 = 1 (it multiplies the zero state C_0, so its value is unused).
  const T = gap.length
  const first = sub(sliceAxis(m, 0, 0, 1), sliceAxis(logF, 0, 0, 1))
  const mPrev = concat([first, sliceAxis(m, 0, 0, T - 1)])
  const fStab = exp(sub(add(logF, mPrev), m))
  const iStab = exp(sub(iPre, m))
  const writes = mul(expandDims(expandDims(iStab, -1), -1), einsum('tv,tk->tvk', v, k))
  const C = linearRecurrence(expandDims(expandDims(fStab, -1), -1), writes)
  const n = linearRecurrence(expandDims(fStab, -1), mul(expandDims(iStab, -1), k))
  const num = einsum('tvk,tk->tv', C, q)
  const den = maximum(abs(sum(mul(n, q), -1)), exp(neg(m)))
  return { outputs: div(num, expandDims(den, -1)), stabiliser: m }
}

/**
 * The mLSTM in its parallel form: the stabilised gated matrix D_ts = exp(F_t − F_s + ĩ_s − m_t) (zero above the
 * diagonal) times the scores, S = (Q Kᵀ) ∘ D, then h̃_t = Σ_s S_ts v_s / max(|Σ_s S_ts|, e^(−m_t)). Equal to
 * `mlstmRecurrent`; O(T²) time and memory.
 */
export function mlstmParallel(
  q: TensorLike,
  k: TensorLike,
  v: TensorLike,
  iPre: TensorLike,
  fPre: TensorLike,
  forget: MlstmForget = 'sigmoid',
) {
  const F = cumsum(logForgetGates(fPre, forget))
  const logD = add(sub(expandDims(F, -1), expandDims(F, 0)), expandDims(iPre, 0))
  const steps = arange(toFlat(F).length)
  const causal = greaterEqual(expandDims(steps, -1), expandDims(steps, 0))
  const masked = where(causal, logD, Number.NEGATIVE_INFINITY)
  const m = max(masked, -1)
  const D = exp(sub(masked, expandDims(m, -1)))
  const scores = mul(matmul(q, transpose(k)), D)
  const den = maximum(abs(sum(scores, -1)), exp(neg(m)))
  return { outputs: div(matmul(scores, v), expandDims(den, -1)), stabiliser: m }
}
