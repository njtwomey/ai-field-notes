/**
 * Low-rank and hashing approximations of a softmax attention matrix as dense n × n matrices, for figures that compare
 * them with the exact matrix: topic-structured tokens, Linformer with mean-pooling projections, Nyström with segment-mean
 * landmarks, angular LSH attention and the misplaced weight. Composed from omai-engine tensor and linear-algebra calls
 * (OMAI_ENGINE_GAPS NF-4: the engine has exact and masked attention, not these approximations).
 */
import { pinv } from 'omai-engine/numerics/linalg'
import { Generator } from 'omai-engine/random'
import { matmul, mul, softmax, tensor, toArray, transpose, type TensorLike, type Value } from 'omai-engine/tensor'

type Rows = number[][]
type ReadRows = readonly (readonly number[])[]

const asRows = (x: Value): Rows => toArray(x) as Rows
const t = (x: ReadRows) => tensor(x as Rows)
/** softmax(β x) along each row. */
const softmaxRows = (x: TensorLike, beta: number) => softmax(mul(x, beta), -1)

/**
 * Queries and keys for c topics in runs: token i belongs to topic ⌊ic/n⌋, and its query and key are the topic's centre
 * plus independent Gaussian noise of standard deviation `spread`, scaled to unit length. With c = 0 they are pure
 * noise. The centres, the query noise and the key noise are drawn from a Generator seeded with `seed`, in that order.
 */
export function topicTokens(seed: number, n: number, d: number, topics: number, spread: number) {
  const g = new Generator(seed)
  const centres = asRows(g.normal([Math.max(1, topics), d]))
  const nq = asRows(g.normal([n, d]))
  const nk = asRows(g.normal([n, d]))
  const topic = Array.from({ length: n }, (_, i) => (topics > 0 ? Math.floor((i * topics) / n) : 0))
  const unit = (noise: number[], i: number) => {
    const v = noise.map((z, j) => (topics > 0 ? centres[topic[i]][j] : 0) + spread * z)
    const r = Math.hypot(...v)
    return v.map((x) => x / r)
  }
  return { q: nq.map(unit), k: nk.map(unit), topic }
}

/** The k × n matrix that averages n positions over k consecutive segments of near-equal length. */
export function segmentMeans(n: number, k: number): Rows {
  return Array.from({ length: k }, (_, a) => {
    const lo = Math.round((a * n) / k)
    const hi = Math.round(((a + 1) * n) / k)
    return Array.from({ length: n }, (_, j) => (j >= lo && j < hi ? 1 / (hi - lo) : 0))
  })
}

/** Linformer's attention as an n × n matrix: softmax(β Q (E K)ᵀ) E, with E = F the k × n projection `e`. */
export function linformerMatrix(q: ReadRows, k: ReadRows, beta: number, e: ReadRows): Rows {
  const E = t(e)
  const projected = matmul(E, t(k))
  return asRows(matmul(softmaxRows(matmul(t(q), transpose(projected)), beta), E))
}

/**
 * Nyströmformer's attention as an n × n matrix with segment-mean landmarks: F̃ Ã⁺ B̃, where singular values of Ã below
 * `rtol` times the largest are dropped from its pseudo-inverse (default 0.03; Ã is often ill-conditioned, and
 * Nyströmformer's iterative pseudo-inverse has the same regularising effect). Rows sum to about 1 but can have negative
 * entries.
 */
export function nystromMatrix(q: ReadRows, k: ReadRows, beta: number, landmarks: number, rtol = 0.03): Rows {
  const seg = t(segmentMeans(q.length, landmarks))
  const Q = t(q)
  const K = t(k)
  const ql = matmul(seg, Q)
  const kl = matmul(seg, K)
  const f = softmaxRows(matmul(Q, transpose(kl)), beta)
  const a = softmaxRows(matmul(ql, transpose(kl)), beta)
  const b = softmaxRows(matmul(ql, transpose(K)), beta)
  return asRows(matmul(matmul(f, pinv(a, rtol)), b))
}

/** Random d × b/2 rotations for angular LSH, one per round, drawn from a Generator seeded with `seed`, round by round. */
export function angularRotations(seed: number, d: number, buckets: number, rounds: number): Rows[] {
  const g = new Generator(seed)
  return Array.from({ length: rounds }, () => asRows(g.normal([d, Math.max(1, buckets / 2)])))
}

/** Angular LSH buckets h(x) = argmax([xR; −xR]) of every vector in every round (rounds × n, values 0 … b − 1). */
export function angularBuckets(xs: ReadRows, rotations: readonly ReadRows[]): number[][] {
  return rotations.map((r) =>
    asRows(matmul(t(xs), t(r))).map((row) => {
      let best = 0
      let top = Number.NEGATIVE_INFINITY
      row.forEach((v, j) => {
        if (v > top) [top, best] = [v, j]
        if (-v > top) [top, best] = [-v, j + row.length]
      })
      return best
    }),
  )
}

/**
 * LSH attention as an n × n matrix: query i attends, with the softmax restricted to them, to the keys that share its
 * bucket in at least one round; a query whose buckets hold no key attends to the key at its own position.
 */
export function lshAttentionMatrix(q: ReadRows, k: ReadRows, beta: number, rotations: readonly ReadRows[]) {
  const n = q.length
  const hq = angularBuckets(q, rotations)
  const hk = angularBuckets(k, rotations)
  const scores = asRows(matmul(t(q), transpose(t(k))))
  let total = 0
  const masked = scores.map((row, i) => {
    const out = row.map((x, j) => (hq.some((h, r) => h[i] === hk[r][j]) ? x : Number.NEGATIVE_INFINITY))
    if (out.every((x) => x === Number.NEGATIVE_INFINITY)) out[i] = row[i]
    total += out.filter((x) => x !== Number.NEGATIVE_INFINITY).length
    return out
  })
  return { weights: asRows(softmaxRows(tensor(masked), beta)), keysPerQuery: total / n }
}

/** The mean over rows of the total variation ½ Σⱼ |P̂ᵢⱼ − Pᵢⱼ| (rows not renormalised). */
export function rowTotalVariation(approx: ReadRows, exact: ReadRows): number {
  let s = 0
  exact.forEach((row, i) => {
    let r = 0
    row.forEach((p, j) => (r += Math.abs(approx[i][j] - p)))
    s += r / 2
  })
  return s / exact.length
}
