/**
 * Block-sparse attention by selection (MoBA, NSA's selected branch): score every query against a summary of each block of
 * keys, keep the best blocks per query, and measure how much of the full softmax weight the kept keys hold. Composed from
 * omai-engine tensor calls (OMAI_ENGINE_GAPS NF-4: the engine has the sparse masks, not block selection).
 */
import { matmul, mul, sum, tensor, toArray, toFlat, transpose, type TensorLike } from 'omai-engine/tensor'

/**
 * The score of every query against every block of keys, s_ib = scale · q_iᵀ k̄_b with k̄_b the mean of the keys of block
 * b (the last block may be shorter). Blocks that start after query i get −∞ when causal (the default).
 */
export function blockScores(
  q: readonly (readonly number[])[],
  k: readonly (readonly number[])[],
  blockSize: number,
  options: { causal?: boolean; scale?: number } = {},
): number[][] {
  const n = k.length
  const d = k[0]?.length ?? 0
  const { causal = true, scale = 1 / Math.sqrt(d) } = options
  const nb = Math.ceil(n / blockSize)
  // The block means as one averaging matrix [nb, n] applied to the keys.
  const averaging = Array.from({ length: nb }, (_, b) => {
    const lo = b * blockSize
    const hi = Math.min(n, lo + blockSize)
    return Array.from({ length: n }, (_, j) => (j >= lo && j < hi ? 1 / (hi - lo) : 0))
  })
  const summary = matmul(tensor(averaging), tensor(k as number[][]))
  const scores = toArray(mul(matmul(tensor(q as number[][]), transpose(summary)), scale)) as number[][]
  return scores.map((row, i) => row.map((s, b) => (causal && b * blockSize > i ? Number.NEGATIVE_INFINITY : s)))
}

/**
 * The blocks each query keeps: the fixed ones (its own block, the first) and the `topK` highest-scoring others among
 * the visible blocks (finite scores; ties go to the earlier block), in increasing order.
 */
export function selectBlocks(
  scores: readonly (readonly number[])[],
  blockSize: number,
  options: { topK?: number; current?: boolean; first?: boolean; causal?: boolean } = {},
): number[][] {
  const { topK = 2, current = true, first = false, causal = true } = options
  return scores.map((row, i) => {
    const own = Math.floor(i / blockSize)
    const kept = new Set<number>()
    if (current) kept.add(own)
    if (first) kept.add(0)
    const ranked = row
      .map((s, b) => ({ s, b }))
      .filter(({ s, b }) => Number.isFinite(s) && !kept.has(b) && (!causal || b * blockSize <= i))
      .sort((x, y) => y.s - x.s || x.b - y.b)
    for (const { b } of ranked.slice(0, topK)) kept.add(b)
    return [...kept].sort((a, b) => a - b)
  })
}

/** The token-level mask of a block selection: query i scores key j when j's block is kept for i (and j ≤ i when causal). */
export function blockSparseMask(
  n: number,
  blockSize: number,
  selected: readonly (readonly number[])[],
  causal = true,
): number[][] {
  return selected.map((blocks, i) => {
    const row = new Array<number>(n).fill(0)
    for (const b of blocks)
      for (let j = b * blockSize; j < Math.min(n, (b + 1) * blockSize); j++) if (!causal || j <= i) row[j] = 1
    return row
  })
}

/** The share of each query's attention weight that falls inside a mask, Σⱼ W_ij [M_ij ≠ 0]. */
export function capturedWeight(weights: TensorLike, mask: TensorLike): number[] {
  return toFlat(sum(mul(weights, mask), -1))
}
