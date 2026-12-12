/**
 * Figure-specific helpers of the attention specimens, composed where omai-engine has no method: T5's relative-position
 * buckets, the RoPE frequencies under NTK-aware and YaRN rescaling, the key–value cache of an attention layout, and a
 * FlashAttention-style tiled pass with the online softmax, recorded tile by tile.
 */

/** T5's bucket of a relative position (key − query): exact buckets near zero, logarithmic ones out to maxDistance. */
export function t5Bucket(
  relative: number,
  options: { readonly buckets: number; readonly maxDistance: number; readonly bidirectional: boolean },
): number {
  let n = options.buckets
  let out = 0
  let distance: number
  if (options.bidirectional) {
    n = Math.floor(n / 2)
    if (relative > 0) out += n
    distance = Math.abs(relative)
  } else distance = -Math.min(relative, 0)
  const exact = Math.floor(n / 2)
  if (distance < exact) return out + distance
  const large = exact + Math.floor((Math.log(distance / exact) / Math.log(options.maxDistance / exact)) * (n - exact))
  return out + Math.min(large, n - 1)
}

/** How RoPE's frequencies are rescaled for a longer context. */
export type RopeScaling = 'none' | 'linear' | 'ntk' | 'yarn'

/**
 * The RoPE frequencies θ_i (radians per position) for width d and base b under a rescaling by factor s: none
 * (b^(−2i/d)), position interpolation (θ_i / s), NTK-aware (the base raised to b s^(d/(d−2))), or YaRN (interpolate
 * only the pairs whose wavelength exceeds the original context, ramping between α = 1 and β = 32 turns per context).
 */
export function ropeFrequencies(
  d: number,
  base: number,
  scaling: RopeScaling,
  factor: number,
  originalLength = 64,
): number[] {
  const plain = (b: number) => Array.from({ length: d / 2 }, (_, i) => b ** ((-2 * i) / d))
  switch (scaling) {
    case 'none':
      return plain(base)
    case 'linear':
      return plain(base).map((th) => th / factor)
    case 'ntk':
      return plain(base * factor ** (d / (d - 2)))
    case 'yarn':
      return plain(base).map((th) => {
        const turns = (originalLength * th) / (2 * Math.PI)
        const keep = Math.min(1, Math.max(0, (turns - 1) / (32 - 1)))
        return (1 - keep) * (th / factor) + keep * th
      })
  }
}

/** An attention layout's cache: bytes per token and in all, and its share of multi-head attention's. */
export interface KvCacheSize {
  readonly bytesPerToken: number
  readonly bytes: number
  readonly relativeToMultiHead: number
}

/**
 * The key–value cache of a decoder: per token, a key and a value per layer and key–value head (2 L g d_h numbers), or
 * one latent plus a rotary key per layer (L (d_c + d_R), multi-head latent attention).
 */
export function kvCacheSize(
  model: {
    readonly layers: number
    readonly heads: number
    readonly headDim: number
    readonly bytesPerValue: number
    readonly kvHeads?: number
    readonly latent?: { readonly dim: number; readonly ropeDim: number }
  },
  context: number,
  batch: number,
): KvCacheSize {
  const perToken = model.latent
    ? model.layers * (model.latent.dim + model.latent.ropeDim) * model.bytesPerValue
    : 2 * model.layers * (model.kvHeads ?? model.heads) * model.headDim * model.bytesPerValue
  const multiHead = 2 * model.layers * model.heads * model.headDim * model.bytesPerValue
  return { bytesPerToken: perToken, bytes: perToken * context * batch, relativeToMultiHead: perToken / multiHead }
}

/** One tile of a tiled attention pass: the query rows and key columns it covers (half-open ranges). */
export interface Tile {
  readonly queries: readonly [number, number]
  readonly keys: readonly [number, number]
}

/** The state after some tiles: the running maximum m, normaliser ℓ and accumulator a of every query. */
export interface FlashStep {
  /** Tiles folded in so far. */
  readonly t: number
  readonly tile: Tile | null
  readonly tiles: readonly Tile[]
  readonly skipped: number
  readonly max: number[]
  readonly normaliser: number[]
  /** [queries][value width]. */
  readonly accumulator: number[][]
}

/**
 * FlashAttention's tiled pass recorded tile by tile: query blocks in order, and within each the key blocks; each tile's
 * scores (scale 1/√d) update every query's running maximum, rescale its normaliser and accumulator by exp(m_old −
 * m_new), and add exp(s − m_new) and exp(s − m_new) v. With `causal`, tiles wholly above the diagonal are skipped and
 * cells above it ignored. a/ℓ ends on softmax(QKᵀ/√d)V.
 */
export function flashAttentionSteps(
  q: readonly (readonly number[])[],
  k: readonly (readonly number[])[],
  v: readonly (readonly number[])[],
  options: { readonly queryBlock: number; readonly keyBlock: number; readonly causal: boolean },
): FlashStep[] {
  const T = q.length
  const S = k.length
  const dv = v[0]?.length ?? 0
  const scale = 1 / Math.sqrt(q[0]?.length ?? 1)
  const tiles: Tile[] = []
  let skipped = 0
  for (let q0 = 0; q0 < T; q0 += options.queryBlock)
    for (let k0 = 0; k0 < S; k0 += options.keyBlock) {
      const tile: Tile = {
        queries: [q0, Math.min(T, q0 + options.queryBlock)],
        keys: [k0, Math.min(S, k0 + options.keyBlock)],
      }
      if (options.causal && k0 > tile.queries[1] - 1) skipped++
      else tiles.push(tile)
    }
  const max = Array.from({ length: T }, () => Number.NEGATIVE_INFINITY)
  const normaliser = Array.from({ length: T }, () => 0)
  const accumulator = Array.from({ length: T }, () => Array.from({ length: dv }, () => 0))
  const snapshot = (t: number, tile: Tile | null): FlashStep => ({
    t,
    tile,
    tiles,
    skipped,
    max: [...max],
    normaliser: [...normaliser],
    accumulator: accumulator.map((r) => [...r]),
  })
  const out = [snapshot(0, null)]
  tiles.forEach((tile, n) => {
    for (let i = tile.queries[0]; i < tile.queries[1]; i++) {
      const scores: [number, number][] = []
      for (let j = tile.keys[0]; j < tile.keys[1]; j++) {
        if (options.causal && j > i) continue
        let s = 0
        for (let c = 0; c < (q[i]?.length ?? 0); c++) s += (q[i]?.[c] ?? 0) * (k[j]?.[c] ?? 0)
        scores.push([j, s * scale])
      }
      if (scores.length === 0) continue
      const mNew = Math.max(max[i] ?? Number.NEGATIVE_INFINITY, ...scores.map(([, s]) => s))
      const shrink = Number.isFinite(max[i] ?? Number.NEGATIVE_INFINITY) ? Math.exp((max[i] ?? 0) - mNew) : 0
      normaliser[i] = (normaliser[i] ?? 0) * shrink
      const acc = accumulator[i] ?? []
      for (let c = 0; c < dv; c++) acc[c] = (acc[c] ?? 0) * shrink
      for (const [j, s] of scores) {
        const w = Math.exp(s - mNew)
        normaliser[i] = (normaliser[i] ?? 0) + w
        for (let c = 0; c < dv; c++) acc[c] = (acc[c] ?? 0) + w * (v[j]?.[c] ?? 0)
      }
      max[i] = mNew
    }
    out.push(snapshot(n + 1, tile))
  })
  return out
}
