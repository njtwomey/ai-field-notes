/**
 * FlashAttention's tiled forward pass for one head, step by step (Dao et al., 2022): the scores are processed one tile
 * of queries by keys at a time and never stored whole. Each query keeps a running maximum m, a running normaliser ℓ
 * and an unnormalised output a; a tile with scores s_j and value rows v_j updates them as m' = max(m, max_j s_j),
 * ℓ' = e^{m − m'} ℓ + Σ_j e^{s_j − m'} and a' = e^{m − m'} a + Σ_j e^{s_j − m'} v_j. Once every tile is seen, a / ℓ is
 * exactly softmax(s) V. Under a causal mask (query i sees keys j ≤ i + Tk − Tq), tiles wholly above the diagonal are
 * skipped.
 */

/** A tile: query rows [queries[0], queries[1]) against key rows [keys[0], keys[1]). */
export type AttentionTile = { readonly queries: readonly [number, number]; readonly keys: readonly [number, number] }

/** The state after t tiles. */
export interface FlashAttentionState {
  /** Tiles processed. */
  readonly t: number
  /** Running maximum score per query (−∞ before any tile), length Tq. */
  readonly max: Float64Array
  /** Running normaliser ℓ per query, length Tq. */
  readonly normaliser: Float64Array
  /** Running unnormalised output a per query, row-major Tq × d_v. */
  readonly accumulator: Float64Array
  /** The tile the last step processed (null at t = 0). */
  readonly tile: AttentionTile | null
  /** Every tile, in processing order (query blocks outer, key blocks inner; causal skips removed). */
  readonly tiles: readonly AttentionTile[]
  /** Tiles skipped because the causal mask hides them entirely. */
  readonly skipped: number
}

export interface FlashAttentionOptions {
  /** Queries per tile (default 4). */
  queryBlock?: number
  /** Keys per tile (default 4). */
  keyBlock?: number
  /** Causal masking (default false). */
  causal?: boolean
  /** Score scale (default 1/√d). */
  scale?: number
}

/**
 * Every state of the tiled pass, from the empty state (t = 0) to the state after the last tile.
 *
 * @param q - Queries, row-major Tq × d.
 * @param k - Keys, row-major Tk × d.
 * @param v - Values, row-major Tk × d_v.
 * @param d - The query and key width d.
 * @param dv - The value width d_v.
 */
export function flashAttentionSteps(
  q: ArrayLike<number>,
  k: ArrayLike<number>,
  v: ArrayLike<number>,
  d: number,
  dv: number,
  options: FlashAttentionOptions = {},
): FlashAttentionState[] {
  const { queryBlock = 4, keyBlock = 4, causal = false } = options
  const scale = options.scale ?? 1 / Math.sqrt(d)
  const tq = q.length / d
  const tk = k.length / d
  const shift = tk - tq
  const tiles: AttentionTile[] = []
  let skipped = 0
  for (let q0 = 0; q0 < tq; q0 += queryBlock) {
    for (let k0 = 0; k0 < tk; k0 += keyBlock) {
      const q1 = Math.min(q0 + queryBlock, tq)
      if (causal && k0 > q1 - 1 + shift) skipped++
      else tiles.push({ queries: [q0, q1], keys: [k0, Math.min(k0 + keyBlock, tk)] })
    }
  }
  const states: FlashAttentionState[] = [
    {
      t: 0,
      max: new Float64Array(tq).fill(Number.NEGATIVE_INFINITY),
      normaliser: new Float64Array(tq),
      accumulator: new Float64Array(tq * dv),
      tile: null,
      tiles,
      skipped,
    },
  ]
  for (const tile of tiles) {
    const prev = states[states.length - 1]
    const m = Float64Array.from(prev.max)
    const l = Float64Array.from(prev.normaliser)
    const a = Float64Array.from(prev.accumulator)
    const [q0, q1] = tile.queries
    const [k0, k1] = tile.keys
    for (let i = q0; i < q1; i++) {
      const scores: number[] = []
      let tileMax = Number.NEGATIVE_INFINITY
      for (let j = k0; j < k1; j++) {
        let s = Number.NEGATIVE_INFINITY
        if (!causal || j <= i + shift) {
          s = 0
          for (let c = 0; c < d; c++) s += q[i * d + c] * k[j * d + c]
          s *= scale
        }
        scores.push(s)
        tileMax = Math.max(tileMax, s)
      }
      const mNew = Math.max(m[i], tileMax)
      if (mNew === Number.NEGATIVE_INFINITY) continue
      const decay = m[i] === Number.NEGATIVE_INFINITY ? 0 : Math.exp(m[i] - mNew)
      l[i] *= decay
      for (let c = 0; c < dv; c++) a[i * dv + c] *= decay
      scores.forEach((s, jj) => {
        if (s === Number.NEGATIVE_INFINITY) return
        const p = Math.exp(s - mNew)
        l[i] += p
        for (let c = 0; c < dv; c++) a[i * dv + c] += p * v[(k0 + jj) * dv + c]
      })
      m[i] = mNew
    }
    states.push({ t: prev.t + 1, max: m, normaliser: l, accumulator: a, tile, tiles, skipped })
  }
  return states
}
