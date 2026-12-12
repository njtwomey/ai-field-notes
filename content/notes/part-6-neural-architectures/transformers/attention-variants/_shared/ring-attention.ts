/**
 * Ring attention for one head, step by step (Liu, Zaharia and Abbeel, 2024): the sequence is split over P devices,
 * each keeps its own queries, and the key and value blocks travel round a ring, one hop per step. At step s (from 0)
 * device i holds the keys and values of device (i - s) mod P and folds them into the running maximum m, normaliser ℓ and
 * unnormalised output a of each of its queries with the online-softmax merge of FlashAttention:
 * m' = max(m, max_j s_j), ℓ' = e^{m - m'} ℓ + Σ_j e^{s_j - m'}, a' = e^{m - m'} a + Σ_j e^{s_j - m'} v_j. After P steps
 * every query has seen every key, and a / ℓ is exact attention. Tokens go to devices in contiguous blocks, or striped
 * (token t on device t mod P), which balances the work of a causal mask (Brandon et al., 2023). It stands in for a
 * missing omai-engine function (`ringAttentionAlgorithm`, see OMAI_ENGINE_GAPS.md).
 */

/** How tokens are assigned to devices. */
export type RingLayout = 'contiguous' | 'striped'

/** The input of {@link ringAttentionSteps}. */
export interface RingInput {
  /** Queries, keys and values, row-major: n × d, n × d and n × dv. */
  readonly q: ArrayLike<number>
  readonly k: ArrayLike<number>
  readonly v: ArrayLike<number>
  readonly d: number
  readonly dv: number
  /** Devices on the ring; must divide the number of tokens. */
  readonly devices: number
  readonly causal: boolean
  readonly layout: RingLayout
}

/** The state after a number of ring steps. */
export interface RingState {
  /** Steps taken (0 to P). */
  readonly t: number
  /** The device that owns each token. */
  readonly owner: readonly number[]
  /** For each device, the device whose keys and values it processed at this step (-1 at t = 0). */
  readonly holds: readonly number[]
  /** Running maximum, normaliser and unnormalised output (n × dv) of every query. */
  readonly max: Float64Array
  readonly normaliser: Float64Array
  readonly accumulator: Float64Array
  /** The step (1 to P) at which each query-key pair was folded in, NaN if not yet or masked; n × n, row i is query i. */
  readonly folded: number[][]
  /** Query-key pairs each device computed at each step so far, `[step][device]`. */
  readonly work: number[][]
}

/** The device of token t under a layout of n tokens on p devices. */
export const ownerOf = (t: number, n: number, p: number, layout: RingLayout): number =>
  layout === 'striped' ? t % p : Math.floor(t / (n / p))

/** Every state of the ring pass, from the empty state to the state after P steps. */
export function ringAttentionSteps(input: RingInput): RingState[] {
  const { q, k, v, d, dv, causal, layout } = input
  const n = Math.round(q.length / d)
  const p = Math.max(1, Math.round(input.devices))
  const scale = 1 / Math.sqrt(d)
  const owner = Array.from({ length: n }, (_, t) => ownerOf(t, n, p, layout))
  const tokensOf = Array.from({ length: p }, (_, dev) => owner.flatMap((o, t) => (o === dev ? [t] : [])))
  const first: RingState = {
    t: 0,
    owner,
    holds: Array.from({ length: p }, () => -1),
    max: new Float64Array(n).fill(Number.NEGATIVE_INFINITY),
    normaliser: new Float64Array(n),
    accumulator: new Float64Array(n * dv),
    folded: Array.from({ length: n }, () => new Array<number>(n).fill(Number.NaN)),
    work: [],
  }
  const states = [first]
  for (let s = 0; s < p; s++) {
    const prev = states[states.length - 1] ?? first
    const m = Float64Array.from(prev.max)
    const l = Float64Array.from(prev.normaliser)
    const a = Float64Array.from(prev.accumulator)
    const folded = prev.folded.map((row) => row.slice())
    const holds = Array.from({ length: p }, (_, dev) => (((dev - s) % p) + p) % p)
    const work = holds.map(() => 0)
    holds.forEach((src, dev) => {
      const keys = tokensOf[src] ?? []
      for (const i of tokensOf[dev] ?? []) {
        const scores: { j: number; s: number }[] = []
        for (const j of keys) {
          if (causal && j > i) continue
          let dot = 0
          for (let c = 0; c < d; c++) dot += (q[i * d + c] ?? 0) * (k[j * d + c] ?? 0)
          scores.push({ j, s: dot * scale })
        }
        if (scores.length === 0) continue
        work[dev] = (work[dev] ?? 0) + scores.length
        const blockMax = Math.max(...scores.map((e) => e.s))
        const mi = m[i] ?? Number.NEGATIVE_INFINITY
        const mNew = Math.max(mi, blockMax)
        const decay = mi === Number.NEGATIVE_INFINITY ? 0 : Math.exp(mi - mNew)
        l[i] = (l[i] ?? 0) * decay
        for (let c = 0; c < dv; c++) a[i * dv + c] = (a[i * dv + c] ?? 0) * decay
        for (const { j, s: sc } of scores) {
          const w = Math.exp(sc - mNew)
          l[i] = (l[i] ?? 0) + w
          for (let c = 0; c < dv; c++) a[i * dv + c] = (a[i * dv + c] ?? 0) + w * (v[j * dv + c] ?? 0)
          const row = folded[i]
          if (row !== undefined) row[j] = s + 1
        }
        m[i] = mNew
      }
    })
    states.push({ t: s + 1, owner, holds, max: m, normaliser: l, accumulator: a, folded, work: [...prev.work, work] })
  }
  return states
}
