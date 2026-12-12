/**
 * Routing rules for mixture-of-experts layers, composed for the block-design figures. Token-choice top-k, expert choice
 * and the router probabilities come from omai-engine (`blocks.topKRouting`, `blocks.expertChoiceRouting`); this module
 * adds what the engine lacks: a capacity limit for top-k token choice, the soft-mixture dispatch and combine weights,
 * and routing by a fixed hash of the token id. Each stands in for a missing engine function (OMAI_ENGINE_GAPS.md,
 * block-design-1).
 */
import { blocks } from 'omai-engine/nn'
import { Generator, keyFromPath } from 'omai-engine/random'
import { softmax, toFlat } from 'omai-engine/tensor'

/** A routing decision for T tokens and E experts as plain row-major arrays. */
export interface PlainRouting {
  /** Tokens and experts. */
  readonly T: number
  readonly E: number
  /** 1 where the router asked for the (token, expert) pair, `[T * E]` (before any capacity limit). */
  readonly wanted: number[]
  /** 1 where the expert actually processes the token, `[T * E]`. */
  readonly kept: number[]
  /** The router's softmax probabilities over experts, `[T * E]`. */
  readonly probs: number[]
}

/**
 * Stand-in for a `capacity` option of the engine's `topKRouting`: each token asks for its k most probable experts, and
 * each expert keeps the first `capacity` tokens that ask for it, in token order. The rest of the requests are dropped
 * (the token passes that expert by through the residual connection).
 *
 * @param logits - Router logits, `T` rows of `E`.
 * @param k - Experts per token.
 * @param capacity - Tokens each expert can take.
 */
export function tokenChoice(logits: number[][], k: number, capacity: number): PlainRouting {
  const T = logits.length
  const E = logits[0]?.length ?? 0
  const routing = blocks.topKRouting(logits, k)
  const wanted = Array.from(toFlat(routing.dispatch))
  const probs = Array.from(toFlat(routing.probs))
  return { T, E, wanted, kept: withCapacity(wanted, E, capacity), probs }
}

/** Keep, for each expert, the first `capacity` tokens in token order among those that asked for it. */
export function withCapacity(wanted: readonly number[], E: number, capacity: number): number[] {
  const used = new Array<number>(E).fill(0)
  return wanted.map((w, i) => {
    const e = i % E
    if (w === 0 || (used[e] ?? 0) >= capacity) return 0
    used[e] = (used[e] ?? 0) + 1
    return 1
  })
}

/** Expert choice (engine `expertChoiceRouting`): each expert takes the `capacity` tokens it scores highest. */
export function expertChoice(logits: number[][], capacity: number): PlainRouting {
  const T = logits.length
  const E = logits[0]?.length ?? 0
  const routing = blocks.expertChoiceRouting(logits, capacity)
  const kept = Array.from(toFlat(routing.dispatch))
  return { T, E, wanted: kept, kept, probs: Array.from(toFlat(routing.probs)) }
}

/**
 * Stand-in for a soft-mixture routing in the engine (Puigcerver et al. 2024), with `p` slots per expert. The logits
 * `[T, E * p]` are one score per token and slot. The dispatch weights are a softmax over tokens (each slot is a convex
 * combination of all tokens); the combine weights are a softmax over slots (each output token is a convex combination
 * of all output slots).
 *
 * @param logits - Token-by-slot logits, `T` rows of `E * p`.
 * @returns Dispatch and combine weights, each `[T * (E * p)]` row-major.
 */
export function softMixture(logits: number[][]): { dispatch: number[]; combine: number[] } {
  return {
    dispatch: Array.from(toFlat(softmax(logits, 0))),
    combine: Array.from(toFlat(softmax(logits, -1))),
  }
}

/**
 * Stand-in for hash routing in the engine (Roller et al. 2021): token id `ids[t]` goes to expert `table[ids[t]]`, a
 * fixed lookup with no learned parameters; each expert keeps the first `capacity` tokens. There is no router, so
 * `probs` is the one-hot lookup.
 */
export function hashRouting(
  ids: readonly number[],
  table: readonly number[],
  E: number,
  capacity: number,
): PlainRouting {
  const T = ids.length
  const wanted = new Array<number>(T * E).fill(0)
  ids.forEach((id, t) => (wanted[t * E + (table[id] ?? 0)] = 1))
  return { T, E, wanted, kept: withCapacity(wanted, E, capacity), probs: wanted.slice() }
}

/** A hash table that sends each of `V` token ids to an expert drawn uniformly at random (fixed by the seed). */
export function randomHashTable(V: number, E: number, seed: number): number[] {
  return Array.from(toFlat(new Generator(keyFromPath(seed, 7)).integers(0, E, [V])))
}

/**
 * The balanced hash of Roller et al.: token ids sorted by frequency, most frequent first, each given to the expert
 * with the least total frequency so far.
 */
export function balancedHashTable(counts: readonly number[], E: number): number[] {
  const load = new Array<number>(E).fill(0)
  const table = new Array<number>(counts.length).fill(0)
  const order = counts.map((c, id) => [c, id] as const).sort((a, b) => b[0] - a[0] || a[1] - b[1])
  for (const [c, id] of order) {
    const e = load.indexOf(Math.min(...load))
    table[id] = e
    load[e] = (load[e] ?? 0) + c
  }
  return table
}

/**
 * Router logits for a short sentence: each word has its own affinity to each expert (repeated words score alike),
 * plus a smaller per-position term and a shared preference for lower-numbered experts scaled by `skew`.
 */
export function sentenceLogits(ids: readonly number[], V: number, E: number, skew: number, seed: number): number[][] {
  const word = toFlat(new Generator(keyFromPath(seed, 1)).normal([V, E]))
  const position = toFlat(new Generator(keyFromPath(seed, 2)).normal([ids.length, E], 0, 0.4))
  return ids.map((id, t) =>
    Array.from(
      { length: E },
      (_, e) => (word[id * E + e] ?? 0) + (position[t * E + e] ?? 0) + skew * (1 - (2 * e) / Math.max(1, E - 1)),
    ),
  )
}

/** Per-expert totals of a row-major `[T * E]` matrix. */
export function columnSums(m: readonly number[], E: number): number[] {
  const s = new Array<number>(E).fill(0)
  m.forEach((v, i) => (s[i % E] = (s[i % E] ?? 0) + v))
  return s
}

/** Per-token totals of a row-major `[T * E]` matrix. */
export function rowSums(m: readonly number[], E: number): number[] {
  const s = new Array<number>(m.length / E).fill(0)
  m.forEach((v, i) => (s[Math.floor(i / E)] = (s[Math.floor(i / E)] ?? 0) + v))
  return s
}
