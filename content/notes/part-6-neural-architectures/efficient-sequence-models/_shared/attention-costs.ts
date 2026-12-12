/**
 * Leading-order costs of attention and of a decoder's key-value cache, by arithmetic alone (cheap on a drag). The engine's
 * cost model (`omai-engine/nn` layerCost) covers convolution, pooling and dense layers; attention and KV-cache
 * calculators are composed in the site (OMAI_ENGINE_GAPS NF-1).
 */

export type AttentionMethod = 'full' | 'flash' | 'window' | 'block' | 'linear' | 'linformer' | 'lsh'

export type AttentionCostOptions = {
  /** Head width d (default 64). */
  headWidth?: number
  /** Window w of sliding-window attention (default 512). */
  window?: number
  /** Block size B and blocks kept k of block selection (defaults 64 and 8). */
  blockSize?: number
  topK?: number
  /** Feature count m of linear attention (default d). */
  features?: number
  /** Linformer's rank k (default 256). */
  rank?: number
  /** LSH buckets and rounds (defaults 64 and 4). */
  buckets?: number
  rounds?: number
}

/**
 * The cost of one attention head over n tokens: full attention 2n²d multiply-adds and n² scores; FlashAttention the
 * same arithmetic with 2n statistics; a window 2nwd and nw scores; block selection the block summaries (nd), their
 * scores (n ⌈n/B⌉ d) and 2nkBd for the k + 1 kept blocks; linear attention 2nmd + 2nm with an m × d state; Linformer
 * 4nkd; LSH r rounds of hashing (nd b/2) and attention within buckets of about 2n/b keys.
 */
export function attentionCost(
  method: AttentionMethod,
  n: number,
  options: AttentionCostOptions = {},
): { multiplyAdds: number; scoreMemory: number } {
  const d = options.headWidth ?? 64
  switch (method) {
    case 'full':
      return { multiplyAdds: 2 * n * n * d, scoreMemory: n * n }
    case 'flash':
      return { multiplyAdds: 2 * n * n * d, scoreMemory: 2 * n }
    case 'window': {
      const w = Math.min(n, options.window ?? 512)
      return { multiplyAdds: 2 * n * w * d, scoreMemory: n * w }
    }
    case 'block': {
      const B = options.blockSize ?? 64
      const blocks = Math.ceil(n / B)
      const kept = Math.min(blocks, (options.topK ?? 8) + 1)
      const keys = Math.min(n, kept * B)
      return { multiplyAdds: n * d + n * blocks * d + 2 * n * keys * d, scoreMemory: n * blocks + n * keys }
    }
    case 'linear': {
      const m = options.features ?? d
      return { multiplyAdds: 2 * n * m * d + 2 * n * m, scoreMemory: m * d + m }
    }
    case 'linformer': {
      const k = Math.min(n, options.rank ?? 256)
      return { multiplyAdds: 4 * n * k * d, scoreMemory: n * k }
    }
    case 'lsh': {
      const b = Math.max(2, options.buckets ?? 64)
      const r = options.rounds ?? 4
      const keys = Math.min(n, 2 * Math.ceil(n / b))
      return { multiplyAdds: r * (n * d * (b / 2) + 2 * n * keys * d), scoreMemory: r * n * keys }
    }
  }
}

/**
 * The multiply-adds of the parts of a transformer layer that act on each token separately: the query, key, value and
 * output projections (4nd²) and a feed-forward network of hidden width ρd (2ρnd²), so (4 + 2ρ)nd².
 */
export function layerLinearCost(n: number, dModel: number, ffnRatio = 4): number {
  return (4 + 2 * ffnRatio) * n * dModel * dModel
}

export type KvCacheLayout = {
  layers: number
  heads: number
  headDim: number
  /** Key-value heads g (grouped-query attention; default the heads). */
  kvHeads?: number
  /** Latent attention: the latent and RoPE widths stored per layer in place of keys and values. */
  latentDim?: number
  ropeDim?: number
  bytesPerValue?: number
  /** A sliding window caps the tokens held. */
  window?: number
}

/**
 * The memory of a decoder's key-value cache (Pope et al., 2022, §3.1): 2ℓgd_h numbers per token, ℓ(d_c + d_R) for latent
 * attention, with the tokens capped at the window.
 */
export function kvCacheMemory(layout: KvCacheLayout, length: number, batch = 1) {
  const { layers, heads, headDim, bytesPerValue = 2 } = layout
  const full = 2 * layers * heads * headDim
  const valuesPerToken =
    layout.latentDim !== undefined
      ? layers * (layout.latentDim + (layout.ropeDim ?? 0))
      : 2 * layers * (layout.kvHeads ?? heads) * headDim
  const tokens = Math.min(length, layout.window ?? Infinity) * batch
  return {
    valuesPerToken,
    bytesPerToken: valuesPerToken * bytesPerValue,
    tokens,
    bytes: valuesPerToken * bytesPerValue * tokens,
    relativeToMultiHead: valuesPerToken / full,
  }
}
