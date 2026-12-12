/**
 * Count-table stand-ins for the heads of a multi-token predictor, for the multi-token-prediction note. The text is a
 * stream of words drawn independently, with their frequencies in the nursery rhymes, and separated by spaces: within a
 * word the next characters are predictable, and at each space the next word is a fresh draw. Head k predicts the
 * character k places ahead of position t from the last c characters, as relative frequencies counted on a training
 * stream, each context length smoothed towards the next shorter one. A trained network would replace the tables; what
 * the figure shows (loss growing with the offset, drafts that agree with the main head less often the further they
 * look) is the same.
 */
import { nurseryRhymes } from 'omai-engine/datasets'
import { categorical, keyFromPath } from 'omai-engine/random'
import { argmaxOf } from 'omai-engine/base'
import { entropy } from 'omai-engine/information'
import { item, toFlat } from 'omai-engine/tensor'

/** Weight of the shorter context in each head's estimate. */
const PRIOR = 10
const TRAIN_WORDS = 4000
const TEST_WORDS = 600

/** The rhymes' words with their counts. */
const WORD_COUNTS: ReadonlyMap<string, number> = (() => {
  const counts = new Map<string, number>()
  for (const doc of nurseryRhymes().documents ?? [])
    for (const w of doc.toLowerCase().match(/[a-z']+/g) ?? []) counts.set(w, (counts.get(w) ?? 0) + 1)
  return counts
})()
const WORDS = [...WORD_COUNTS.keys()].sort()

/** The characters of the stream: token i is STREAM_CHARS[i]. */
export const STREAM_CHARS: readonly string[] = [...new Set([' ', ...WORDS.join('')])].sort()
const V = STREAM_CHARS.length
const INDEX = new Map(STREAM_CHARS.map((c, i) => [c, i]))

/** A stream of words drawn with the rhymes' frequencies, as character ids. */
function wordStream(words: number, seed: number): number[] {
  const draws = toFlat(
    categorical(
      keyFromPath(seed, 1),
      WORDS.map((w) => WORD_COUNTS.get(w) ?? 0),
      [words],
    ),
  ) as number[]
  return [...draws.map((i) => WORDS[i] ?? '').join(' ')].map((ch) => INDEX.get(ch) ?? 0)
}

/** The training stream and the held-out stream (different seeds). */
const TRAIN = wordStream(TRAIN_WORDS, 21)
export const TEST = wordStream(TEST_WORDS, 22)

type Table = Map<string, Map<number, number>>

const keyAt = (ids: readonly number[], t: number, j: number) => {
  const parts: number[] = []
  for (let i = t - j + 1; i <= t; i++) parts.push(i >= 0 ? (ids[i] ?? -1) : -1)
  return `${j}:${parts.join(',')}`
}

/** A head: the smoothed distribution of the character k ahead of position t of a sequence. */
export interface Head {
  readonly k: number
  dist(ids: readonly number[], t: number): number[]
}

const headCache = new Map<string, Head>()

/**
 * Head k with c characters of context, counted on the training stream.
 *
 * @param c - Characters of context.
 * @param k - The offset predicted (1 is the ordinary next-token head).
 * @returns The head.
 */
export function head(c: number, k: number): Head {
  const id = `${c}/${k}`
  const known = headCache.get(id)
  if (known) return known
  const table: Table = new Map()
  const totals = new Map<string, number>()
  for (let t = 0; t + k < TRAIN.length; t++)
    for (let j = 0; j <= c; j++) {
      const key = keyAt(TRAIN, t, j)
      const row = table.get(key) ?? new Map<number, number>()
      const y = TRAIN[t + k] ?? 0
      row.set(y, (row.get(y) ?? 0) + 1)
      table.set(key, row)
      totals.set(key, (totals.get(key) ?? 0) + 1)
    }
  const dist = (ids: readonly number[], t: number) => {
    // Add-one frequencies without context, then each longer context shrinks towards the shorter one.
    const zero = table.get(keyAt(ids, t, 0))
    const n0 = totals.get(keyAt(ids, t, 0)) ?? 0
    let p = Array.from({ length: V }, (_, y) => ((zero?.get(y) ?? 0) + 1) / (n0 + V))
    for (let j = 1; j <= c; j++) {
      const key = keyAt(ids, t, j)
      const row = table.get(key)
      if (!row) break
      const n = totals.get(key) ?? 0
      p = p.map((q, y) => ((row.get(y) ?? 0) + PRIOR * q) / (n + PRIOR))
    }
    return p
  }
  const h = { k, dist }
  headCache.set(id, h)
  return h
}

/** Result of {@link multiTokenStudy}. */
export interface MultiTokenStudy {
  /** Offsets 1..maxK. */
  readonly offsets: number[]
  /** Held-out cross-entropy of head k in bits per character. */
  readonly loss: number[]
  /** Entropy of the character frequencies in bits: the loss of a head that ignores the context. */
  readonly unigram: number
  /** Mean tokens per forward pass of greedy self-speculative decoding with 1..maxK heads. */
  readonly tokensPerPass: number[]
  /** Share of positions where head k's draft matches the main head's greedy continuation, given the earlier ones do. */
  readonly acceptance: number[]
}

/**
 * Per-head held-out loss and greedy self-speculative acceptance on the held-out word stream.
 *
 * @param c - Characters of context each head sees.
 * @param maxK - The largest number of heads.
 * @returns Loss per offset, the context-free baseline, tokens per pass and per-head acceptance.
 */
export function multiTokenStudy(c: number, maxK: number): MultiTokenStudy {
  const heads = Array.from({ length: maxK }, (_, i) => head(c, i + 1))
  const nll = new Array<number>(maxK).fill(0)
  const n = new Array<number>(maxK).fill(0)
  const accepted = new Array<number>(maxK).fill(0)
  const reached = new Array<number>(maxK).fill(0)
  const passTokens = new Array<number>(maxK).fill(0)
  let positions = 0
  for (let t = 0; t < TEST.length; t++) {
    const dists = heads.map((h) => h.dist(TEST, t))
    dists.forEach((p, i) => {
      const y = TEST[t + i + 1]
      if (y === undefined) return
      nll[i] = (nll[i] ?? 0) - Math.log2(p[y] ?? 0)
      n[i] = (n[i] ?? 0) + 1
    })
    // The main head's greedy continuation from t, against each head's draft from t.
    const chain = TEST.slice(0, t + 1)
    for (let j = 0; j < maxK; j++) chain.push(argmaxOf(heads[0]?.dist(chain, chain.length - 1) ?? []))
    let run = 1
    for (let j = 1; j < maxK; j++) {
      if (run !== j) break
      reached[j] = (reached[j] ?? 0) + 1
      if (argmaxOf(dists[j] ?? []) === chain[t + 1 + j]) {
        accepted[j] = (accepted[j] ?? 0) + 1
        run++
      }
    }
    // With K heads a pass yields the main head's token and the drafts accepted before the first mismatch.
    for (let K = 1; K <= maxK; K++) passTokens[K - 1] = (passTokens[K - 1] ?? 0) + Math.min(run, K)
    positions++
  }
  const counts = new Array<number>(V).fill(0)
  for (const y of TRAIN) counts[y] = (counts[y] ?? 0) + 1
  const unigram = item(entropy(counts, { base: 2 }))
  return {
    offsets: Array.from({ length: maxK }, (_, i) => i + 1),
    loss: nll.map((s, i) => s / Math.max(1, n[i] ?? 1)),
    unigram,
    tokensPerPass: passTokens.map((s) => s / Math.max(1, positions)),
    acceptance: accepted.map((a, j) => (j === 0 ? 1 : a / Math.max(1, reached[j] ?? 1))),
  }
}
