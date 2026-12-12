/**
 * The attention logit of one fixed query and one fixed, similar key (d = 64) placed at query positions m and key
 * positions n, under several position schemes: none, an added sinusoid, Shaw's clipped offset vectors, T5's bucket
 * biases, RoPE, xPos and ALiBi. Shaw's vectors and T5's biases are fixed illustrative values, not learned ones.
 */
import { applyRotary, rotaryAngles } from 'omai-engine/nn'
import { Generator } from 'omai-engine/random'
import {
  add,
  broadcastTo,
  div,
  dot,
  item,
  matmul,
  mul,
  pow,
  reshape,
  stack,
  tensor,
  toArray,
  toFlat,
  transpose,
  type Value,
} from 'omai-engine/tensor'
import { t5RelativeBuckets } from './t5-bucket'

export const D = 64
const BASE = 10000
/** Shaw's offsets are clipped to ±SHAW_CLIP. */
const SHAW_CLIP = 16

export type Scheme = 'none' | 'sinusoid' | 'shaw' | 't5' | 'rope' | 'xpos' | 'alibi'

/** The fixed content: a query and a correlated key (k = q + 0.7·noise) [D], and Shaw's offset vectors [33, D]. */
export type Sample = { q: Value; k: Value; shaw: Value }

export const SAMPLE: Sample = (() => {
  const r = new Generator(11)
  const q = r.normal([D])
  const k = add(q, mul(0.7, r.normal([D])))
  const shaw = mul(0.5, r.normal([2 * SHAW_CLIP + 1, D]))
  return { q, k, shaw }
})()

/** xPos decay per pair, (i/(d/2) + 0.4) / 1.4, applied with exponent position/512 as in the reference code. */
const ZETA = Array.from({ length: D / 2 }, (_, i) => (i / (D / 2) + 0.4) / 1.4)

/** Illustrative learned biases: keys before the query favoured near, falling with bucket; keys after slightly lower. */
const t5Bias = (bucket: number) => (bucket < 16 ? 1.5 - 0.15 * bucket : 1.2 - 0.15 * (bucket - 16))

/** x [D] at each position [P, D]: the sinusoid added, or rotated by RoPE (adjacent pairs), scaled by xPos's ζ^(±t/512). */
function encode(x: Value, positions: readonly number[], scheme: Scheme, decay: 1 | -1): Value {
  const rows = broadcastTo(x, [positions.length, D])
  const angles = rotaryAngles(positions.length, D, { base: BASE, positions })
  if (scheme === 'sinusoid') return add(rows, reshape(stack([angles.sin, angles.cos], -1), [positions.length, D]))
  const rotated = applyRotary(rows, angles, true)
  if (scheme !== 'xpos') return rotated
  const exponents = tensor(positions.map((t) => [(decay * t) / 512]))
  const scale = pow(tensor(ZETA.flatMap((z) => [z, z])), exponents)
  return mul(rotated, scale)
}

/** The logits [ms.length, ns.length] of the query at each position m against the key at each position n. */
export function scoreMatrix(
  scheme: Scheme,
  ms: readonly number[],
  ns: readonly number[],
  slope: number,
  sample: Sample = SAMPLE,
): number[][] {
  const { q, k, shaw } = sample
  if (scheme === 'sinusoid' || scheme === 'rope' || scheme === 'xpos') {
    const logits = div(matmul(encode(q, ms, scheme, 1), transpose(encode(k, ns, scheme, -1))), Math.sqrt(D))
    return toArray(logits) as number[][]
  }
  const content = item(dot(q, k)) / Math.sqrt(D)
  const offsets = ms.map((m) => ns.map((n) => n - m))
  switch (scheme) {
    case 'none':
      return offsets.map((row) => row.map(() => content))
    case 'shaw': {
      const qa = toFlat(matmul(shaw, q))
      const at = (r: number) => qa[Math.max(-SHAW_CLIP, Math.min(SHAW_CLIP, r)) + SHAW_CLIP]
      return offsets.map((row) => row.map((r) => content + at(r) / Math.sqrt(D)))
    }
    case 't5':
      return offsets.map((row) =>
        t5RelativeBuckets(row, { buckets: 32, maxDistance: 128 }).map((b) => content + t5Bias(b)),
      )
    case 'alibi':
      return offsets.map((row) => row.map((r) => content + slope * r))
  }
}
