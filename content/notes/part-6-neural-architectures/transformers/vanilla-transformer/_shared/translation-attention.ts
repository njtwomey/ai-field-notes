/**
 * A hand-built cross-attention on short translation pairs, for the encoder–decoder cross-attention figure. No model is
 * trained: each source word gets a random unit "meaning" vector, each position a sinusoidal position code, and each
 * target word's query is the meaning and position of the source word it translates. Engine attention turns the
 * queries and keys into the m × n weight matrix a trained decoder layer would show for a clean alignment.
 */
import { attention, sinusoidalPositions } from 'omai-engine/nn'
import { Generator, keyFromPath } from 'omai-engine/random'
import { toArray } from 'omai-engine/tensor'

/** Width of the toy keys and queries. */
export const WIDTH = 16
/** Length of the padded source batch: the longest source (7 tokens) plus two padding positions. */
export const PADDED = 9
/** Base of the sinusoidal position code; 10 rather than 10,000 so that nine positions are told apart at width 16. */
const POSITION_BASE = 10

export type PairId = 'fr' | 'de' | 'eea'

export interface TranslationPair {
  readonly id: PairId
  readonly label: string
  readonly source: readonly string[]
  readonly target: readonly string[]
  /** For each target word, the index of the source word it translates (the reference alignment). */
  readonly alignment: readonly number[]
}

export const PAIRS: readonly TranslationPair[] = [
  {
    id: 'fr',
    label: 'English to French',
    source: ['the', 'black', 'cat', 'sat', 'on', 'the', 'mat'],
    target: ['le', 'chat', 'noir', 'était', 'assis', 'sur', 'le', 'tapis'],
    alignment: [0, 2, 1, 3, 3, 4, 5, 6],
  },
  {
    id: 'de',
    label: 'English to German',
    source: ['I', 'have', 'seen', 'the', 'film'],
    target: ['ich', 'habe', 'den', 'Film', 'gesehen'],
    alignment: [0, 1, 3, 4, 2],
  },
  {
    id: 'eea',
    label: 'English to French, reordered phrase',
    source: ['the', 'agreement', 'on', 'the', 'European', 'Economic', 'Area'],
    target: ["l'", 'accord', 'sur', 'la', 'zone', 'économique', 'européenne'],
    alignment: [0, 1, 2, 3, 6, 5, 4],
  },
]

export interface CrossAttentionOptions {
  /** Weight of the position code in queries and keys, against a unit meaning vector. */
  readonly position: number
  /** Factor on every score q · k; a larger query norm in a trained model has the same effect. */
  readonly scale: number
  /** Mask the padding positions of the source batch. */
  readonly maskPadding: boolean
  /** Seed of the meaning vectors. */
  readonly seed: number
}

export interface CrossAttentionResult {
  /** The m × PADDED weights, one row per target word; each row sums to 1. */
  readonly weights: number[][]
  /** Source tokens with the padding positions, length PADDED. */
  readonly columns: string[]
  /** Mean weight a row puts on its reference source word. */
  readonly onReference: number
  /** Mean weight a row puts on padding positions. */
  readonly onPadding: number
  /** Share of rows whose largest weight is on the reference source word. */
  readonly argmaxAgreement: number
}

const unit = (row: number[]): number[] => {
  const n = Math.hypot(...row)
  return row.map((v) => v / n)
}

/**
 * Cross-attention weights of one pair. Keys: k_j = c(word_j) + a·p_j for a source word, a·p_j for padding (a zero
 * embedding, as with a padding index). Queries: q_i = c(word_{a_i}) + a·p_{a_i} for the aligned source position a_i.
 * Weights: softmax(scale · q kᵀ) over the source batch, with padding masked when asked.
 */
export function crossAttentionWeights(pair: TranslationPair, options: CrossAttentionOptions): CrossAttentionResult {
  const { position, scale, maskPadding, seed } = options
  const words = [...new Set(pair.source.map((w) => w.toLowerCase()))]
  const meaning = (toArray(new Generator(keyFromPath(seed, 0)).normal([words.length, WIDTH])) as number[][]).map(unit)
  const codes = (toArray(sinusoidalPositions(PADDED, WIDTH, { base: POSITION_BASE })) as number[][]).map(unit)
  const n = pair.source.length
  const content = (j: number) => meaning[words.indexOf(pair.source[j].toLowerCase())]
  const keys = codes.map((p, j) => p.map((v, d) => (j < n ? content(j)[d] : 0) + position * v))
  const queries = pair.alignment.map((j) => content(j).map((v, d) => v + position * codes[j][d]))
  const allowed = Array.from({ length: PADDED }, (_, j) => j < n)
  const result = attention(queries, keys, keys, {
    scale,
    ...(maskPadding ? { mask: queries.map(() => allowed) } : {}),
  })
  const weights = toArray(result.weights) as number[][]
  const m = weights.length
  const onReference = weights.reduce((s, row, i) => s + row[pair.alignment[i]], 0) / m
  const onPadding = weights.reduce((s, row) => s + row.slice(n).reduce((a, b) => a + b, 0), 0) / m
  const argmaxAgreement = weights.filter((row, i) => row.indexOf(Math.max(...row)) === pair.alignment[i]).length / m
  return {
    weights,
    columns: [...pair.source, ...Array.from({ length: PADDED - n }, () => 'pad')],
    onReference,
    onPadding,
    argmaxAgreement,
  }
}
