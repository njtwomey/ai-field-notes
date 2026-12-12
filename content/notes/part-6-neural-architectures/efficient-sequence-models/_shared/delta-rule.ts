/**
 * The gated delta rule with every state kept, for figures that read the memory after each write. Composed from
 * omai-engine tensor calls (OMAI_ENGINE_GAPS NF-4: the engine's `deltaRule` has no decay and returns no per-step states).
 */
import { add, matmul, mul, outer, stack, sub, tensor, zeros, type Value } from 'omai-engine/tensor'

/**
 * S_t = α S_{t−1} + β (v_t − α S_{t−1} k_t) k_tᵀ over one sequence, token by token, from S_0 = 0: one gradient step of
 * size β on the prediction error of the decayed memory at each key. α = 1 is the plain delta rule (DeltaNet); α < 1 is
 * Gated DeltaNet's decay.
 *
 * @param k The keys, T rows of length d_k (normally of unit length).
 * @param v The values, T rows of length d_v.
 * @returns Every state, [T, d_v, d_k].
 */
export function deltaRuleStates(
  k: readonly (readonly number[])[],
  v: readonly (readonly number[])[],
  beta: number,
  alpha = 1,
): Value {
  const dk = k[0]?.length ?? 0
  const dv = v[0]?.length ?? 0
  let S: Value = zeros([dv, dk])
  const states: Value[] = []
  k.forEach((row, t) => {
    const kt = tensor(row as number[])
    const decayed = mul(alpha, S)
    const error = sub(tensor(v[t] as number[]), matmul(decayed, kt))
    S = add(decayed, mul(beta, outer(error, kt)))
    states.push(S)
  })
  return stack(states)
}
