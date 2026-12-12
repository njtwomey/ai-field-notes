/**
 * Parameter shares of the vocabulary matrices for the embeddings note: a transformer with L blocks of width d and about
 * 12 d² parameters each (attention 4d², feed-forward 8d²), and one (tied) or two (untied) V × d vocabulary matrices.
 * The published models carry their real totals, so the approximation can be read against them.
 */

/** Parameters of the L blocks under the 12 d² approximation. */
export const blockParameters = (d: number, L: number) => 12 * d * d * L

/** The share of all parameters held by the vocabulary matrices. */
export function vocabularyShare(V: number, d: number, L: number, tied: boolean): number {
  const vocab = (tied ? 1 : 2) * V * d
  return vocab / (vocab + blockParameters(d, L))
}

/** The output head's share of the forward FLOPs per token at short context: 2Vd against 2 per block weight. */
export const headFlopShare = (V: number, d: number, L: number) => (V * d) / (V * d + blockParameters(d, L))

export interface PublishedModel {
  readonly id: string
  readonly label: string
  readonly V: number
  readonly d: number
  readonly L: number
  readonly tied: boolean
  /** Published total parameters and the parameters in the vocabulary matrices. */
  readonly total: number
  readonly vocab: number
}

/** Four models whose totals show their tying choice (see the note's table and its sources). */
export const PUBLISHED: readonly PublishedModel[] = [
  { id: 'gpt2', label: 'GPT-2 small', V: 50257, d: 768, L: 12, tied: true, total: 124_439_808, vocab: 38_597_376 },
  {
    id: 'gemma2',
    label: 'Gemma 2 2B',
    V: 256128,
    d: 2304,
    L: 26,
    tied: true,
    total: 2_614_636_800,
    vocab: 590_118_912,
  },
  {
    id: 'llama2',
    label: 'Llama 2 7B',
    V: 32000,
    d: 4096,
    L: 32,
    tied: false,
    total: 6_738_415_616,
    vocab: 262_144_000,
  },
  {
    id: 'llama3',
    label: 'Llama 3 8B',
    V: 128256,
    d: 4096,
    L: 32,
    tied: false,
    total: 8_030_261_248,
    vocab: 1_050_673_152,
  },
]
