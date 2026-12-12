/**
 * Routing by agreement between two layers of capsules (Sabour, Frosst and Hinton, 2017, "Dynamic Routing Between
 * Capsules", §2 and Procedure 1), composed from omai-engine tensor operations for the routing figure. Lower capsule i
 * predicts upper capsule j as û_{j|i} = W_{ij} u_i. Each iteration takes the couplings c_{i·} = softmax_j(b_{i·}), forms
 * s_j = Σ_i c_{ij} û_{j|i}, squashes it to v_j = |s_j|² / (1 + |s_j|²) s_j / |s_j|, and adds the agreement
 * a_{ij} = û_{j|i} · v_j to the logit b_{ij} (zero at the start).
 */
import { add, div, einsum, mul, softmax, sqrt, square, sum, tensor, toArray, type Value } from 'omai-engine/tensor'

/** One iteration of routing: the couplings it used, the upper capsules' inputs and outputs, and the new logits. */
export type RoutingIteration = {
  couplings: number[][]
  inputs: number[][]
  outputs: number[][]
  agreements: number[][]
  logits: number[][]
}

/** Squash each row of s ([J, D]) to the same direction and length |s|² / (1 + |s|²); a zero row stays zero. */
export function squash(s: Value): Value {
  const sq = sum(square(s), -1, true)
  // |s| / (1 + |s|²) multiplies s; the tiny constant keeps a zero row at zero instead of 0/0.
  return mul(s, div(sqrt(add(sq, 1e-300)), add(sq, 1)))
}

/** The predictions û[i][j] = W[i][j] u[i]: weights [I, J, Dout, Din], poses [I, Din], result [I, J, Dout]. */
export function capsulePredictions(weights: readonly number[][][][], poses: readonly number[][]): number[][][] {
  return toArray(einsum('ijdk,ik->ijd', tensor(weights), tensor(poses))) as number[][][]
}

/** Routing by agreement for `iterations` rounds from zero logits, every round recorded. */
export function dynamicRoutingTrace(predictions: readonly number[][][], iterations: number): RoutingIteration[] {
  const u = tensor(predictions)
  const upper = predictions[0]?.length ?? 0
  let logits: Value = tensor(predictions.map(() => new Array<number>(upper).fill(0)))
  const trace: RoutingIteration[] = []
  for (let r = 0; r < iterations; r++) {
    const couplings = softmax(logits, -1)
    const inputs = einsum('ij,ijd->jd', couplings, u)
    const outputs = squash(inputs)
    const agreements = einsum('ijd,jd->ij', u, outputs)
    logits = add(logits, agreements)
    trace.push({
      couplings: toArray(couplings) as number[][],
      inputs: toArray(inputs) as number[][],
      outputs: toArray(outputs) as number[][],
      agreements: toArray(agreements) as number[][],
      logits: toArray(logits) as number[][],
    })
  }
  return trace
}
