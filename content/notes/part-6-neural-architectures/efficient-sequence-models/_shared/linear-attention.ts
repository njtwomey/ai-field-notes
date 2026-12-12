/**
 * Feature maps and the attention matrix of linear attention, for figures that draw it beside softmax attention.
 * Composed from omai-engine tensor calls; the outputs and states themselves come from the engine's `linearAttention`
 * (OMAI_ENGINE_GAPS NF-4: the engine has linear attention, not the Performer features or the weight matrix).
 */
import { elu } from 'omai-engine/nn'
import { Generator } from 'omai-engine/random'
import {
  add,
  arange,
  div,
  exp,
  expandDims,
  greaterEqual,
  matmul,
  mul,
  square,
  sub,
  sum,
  transpose,
  type TensorLike,
  type Value,
  where,
} from 'omai-engine/tensor'

export type FeatureMap = (x: Value) => Value

/** φ(x) = elu(x) + 1 (Katharopoulos et al., 2020), positive everywhere. */
export const eluFeatureMap: FeatureMap = (x) => add(elu(x), 1)

/**
 * The Performer's positive random features for the softmax kernel exp(qᵀk) (Choromanski et al., 2021, Lemma 1):
 * φ(x) = m^(−1/2) exp(Ω x − ‖x‖²/2) for an m × d matrix Ω of standard normals drawn from a Generator seeded with
 * `seed`, so that E[φ(q)ᵀφ(k)] = exp(qᵀk). Apply the 1/√d temperature by scaling queries and keys by d^(−1/4).
 */
export function positiveRandomFeatures(seed: number, d: number, m: number): { featureMap: FeatureMap; omega: Value } {
  const omega = new Generator(seed).normal([m, d])
  const featureMap: FeatureMap = (x) => {
    const projected = matmul(x, transpose(omega))
    const half = mul(0.5, sum(square(x), -1, true))
    return div(exp(sub(projected, half)), Math.sqrt(m))
  }
  return { featureMap, omega }
}

/**
 * The causal weights of linear attention, W_ij = φ(q_i)ᵀφ(k_j) / Σ_{l ≤ i} φ(q_i)ᵀφ(k_l) for j ≤ i and 0 above the
 * diagonal: the matrix that linear attention's outputs are W V of, [T, T] with rows summing to 1.
 */
export function linearAttentionWeights(q: TensorLike, k: TensorLike, featureMap: FeatureMap): Value {
  const scores = matmul(featureMap(q as Value), transpose(featureMap(k as Value)))
  const steps = arange((scores.shape as readonly number[])[0])
  const masked = where(greaterEqual(expandDims(steps, -1), expandDims(steps, 0)), scores, 0)
  return div(masked, sum(masked, -1, true))
}
