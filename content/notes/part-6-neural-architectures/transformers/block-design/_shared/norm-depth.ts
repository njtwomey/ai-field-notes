/**
 * A pre-norm stack of residual blocks at initialisation, normalised with LayerNorm or with RMSNorm, run forward on
 * tokens whose embeddings share a common offset: the scale of the residual stream after each block, and what the
 * normalisation hands to the next sublayer (its RMS and the share of it that lies along the all-ones direction).
 * Width D, ReLU feed-forward branches of width 4D, T tokens, fan-in initialisation, averaged over a few draws.
 */
import { layerNorm, rmsNorm } from 'omai-engine/nn'
import { Generator, keyFromPath } from 'omai-engine/random'
import { add, matmul, relu, toFlat, type Value } from 'omai-engine/tensor'

export const D = 32
export const H = 4 * D
export const T = 16
export const SEEDS = 2

export type NormKind = 'layer' | 'rms'

export interface DepthProfile {
  /** Residual-stream RMS after each block, `[depth]`. */
  readonly stream: number[]
  /** RMS of the normalised sublayer input of each block, `[depth]`. */
  readonly input: number[]
  /** Share of the squared norm of each block's sublayer input along the all-ones direction, `[depth]`. */
  readonly meanShare: number[]
}

/** Root mean square of all entries, and the mean over tokens of the squared-mean share d·mean²/‖x‖² of each row. */
function stats(x: Value): { rms: number; share: number } {
  const v = toFlat(x)
  let total = 0
  let share = 0
  for (let t = 0; t < T; t++) {
    let s = 0
    let q = 0
    for (let k = 0; k < D; k++) {
      const a = v[t * D + k] ?? 0
      s += a
      q += a * a
    }
    total += q
    share += q > 0 ? (s * s) / D / q : 0
  }
  return { rms: Math.sqrt(total / (T * D)), share: share / T }
}

/**
 * The depth profile of a pre-norm stack: `x_{l+1} = x_l + relu(N(x_l) W1) W2` with N LayerNorm or RMSNorm (unit
 * gains), starting from Gaussian embeddings plus `offset` in every coordinate.
 */
export function normDepthProfile(depth: number, norm: NormKind, offset: number): DepthProfile {
  const stream = new Array<number>(depth).fill(0)
  const input = new Array<number>(depth).fill(0)
  const meanShare = new Array<number>(depth).fill(0)
  const N = (v: Value) => (norm === 'layer' ? layerNorm(v, D, { eps: 1e-6 }) : rmsNorm(v, D, { eps: 1e-6 }))
  for (let seed = 0; seed < SEEDS; seed++) {
    const r = new Generator(keyFromPath(0, 211 + seed))
    let x: Value = add(r.normal([T, D]), offset)
    for (let l = 0; l < depth; l++) {
      const W1 = r.normal([D, H], 0, Math.sqrt(2 / D))
      const W2 = r.normal([H, D], 0, Math.sqrt(1 / H))
      const u = N(x)
      const s = stats(u)
      input[l] = (input[l] ?? 0) + s.rms / SEEDS
      meanShare[l] = (meanShare[l] ?? 0) + s.share / SEEDS
      x = add(x, matmul(relu(matmul(u, W1)), W2))
      stream[l] = (stream[l] ?? 0) + stats(x).rms / SEEDS
    }
  }
  return { stream, input, meanShare }
}
