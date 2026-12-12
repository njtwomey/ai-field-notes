/**
 * A probe of what fixed-size memories can hold in multi-query associative recall (MQAR; Arora et al., 2023, "Zoology",
 * §3): N key–value pairs are written, then every key is read once. Keys and value embeddings are random unit vectors in
 * R^d with ideal projections (nothing is trained). Softmax attention reads the cache of all N pairs, linear attention
 * (identity feature map, no normaliser) reads S = Σ v_i k_iᵀ, and the delta rule reads its final state; a read is
 * decoded to the value token whose embedding has the largest dot product with it. Composed from omai-engine calls
 * (OMAI_ENGINE_GAPS NF-4).
 */
import { attention } from 'omai-engine/nn'
import { Generator, keyFromPath } from 'omai-engine/random'
import {
  argmax,
  div,
  einsum,
  norm,
  sliceAxis,
  squeeze,
  toArray,
  toFlat,
  type TensorLike,
  type Value,
} from 'omai-engine/tensor'
import { deltaRuleStates } from './delta-rule.ts'

export type RecallProbeOptions = {
  /** The number of key–value pairs N written before the queries. */
  pairs: number
  /** The key and value dimensions d to try. */
  dims: readonly number[]
  /** The number of random sequences per dimension. */
  trials: number
  /** The number of value tokens the reads are decoded against. */
  valueVocab: number
  /** The scale of the attention scores (a sharp softmax, as trained recall heads have). */
  scale: number
  /** The writing strength β of the delta rule. */
  beta: number
}

export type RecallProbeResult = { dims: number[]; attention: number[]; linear: number[]; delta: number[] }

const unitRows = (x: TensorLike): Value => div(x, norm(x, 2, -1, true))

/** The number of reads whose nearest value embedding (largest dot product) is the right value token. */
function correct(reads: TensorLike, embeddings: TensorLike, values: readonly number[]): number {
  const guesses = toFlat(argmax(einsum('id,vd->iv', reads, embeddings), -1))
  return guesses.reduce((a, g, i) => a + (g === values[i] ? 1 : 0), 0)
}

/**
 * The MQAR accuracy of softmax attention, linear attention and the delta rule at each dimension d. Trial r at dimension
 * d draws from a Generator keyed by (seed, d, r): the pairs' value tokens, then the keys, then the value embeddings.
 */
export function associativeRecallByDimension(seed: number, options: RecallProbeOptions): RecallProbeResult {
  const { pairs: N, dims, trials, valueVocab, scale, beta } = options
  const out: RecallProbeResult = { dims: [...dims], attention: [], linear: [], delta: [] }
  for (const d of dims) {
    let att = 0
    let lin = 0
    let del = 0
    for (let r = 0; r < trials; r++) {
      const g = new Generator(keyFromPath(seed, d, r))
      const values = Array.from(g.integers(0, valueVocab, [N]).data)
      const K = unitRows(g.normal([N, d]))
      const E = unitRows(g.normal([valueVocab, d]))
      const V = toArray(E) as number[][]
      const Vn = values.map((v) => V[v])
      // Every key is read once; the order of the queries does not change any read, since all writes come first.
      const readsAttention = attention(K, K, Vn, { scale }).output
      const readsLinear = einsum('ij,je->ie', einsum('id,jd->ij', K, K), Vn)
      const states = deltaRuleStates(toArray(K) as number[][], Vn, beta)
      const S = squeeze(sliceAxis(states, 0, N - 1, N), 0)
      const readsDelta = einsum('ed,id->ie', S, K)
      att += correct(readsAttention, E, values)
      lin += correct(readsLinear, E, values)
      del += correct(readsDelta, E, values)
    }
    out.attention.push(att / (trials * N))
    out.linear.push(lin / (trials * N))
    out.delta.push(del / (trials * N))
  }
  return out
}
