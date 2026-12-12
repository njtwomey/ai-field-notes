/**
 * A character-level Kneser–Ney language model of the nursery rhymes, wrapped in omai-engine's language-model contract
 * so the engine's decoders (`decodingAlgorithm`, `beamSearchAlgorithm`, `speculativeAlgorithm`) can run on it. The
 * corpus is `nurseryRhymes()`, lower-cased and joined by spaces into one stream of characters; the model is
 * `ngramModel` (interpolated Kneser–Ney) over those characters. The end and unknown tokens are left out of the
 * vocabulary, so every prediction is a character.
 */
import { nurseryRhymes } from 'omai-engine/datasets'
import type { LanguageModel, TokenBatch, Tokenizer } from 'omai-engine/nn'
import { tensor, toArray, type Value } from 'omai-engine/tensor'
import { ngramModel, type NgramModel } from 'omai-engine/text'

/** The training text: every rhyme, lower-cased, in one stream. */
export const CORPUS_TEXT = (nurseryRhymes().documents ?? []).map((d) => d.toLowerCase()).join(' ')

const STREAM = [...CORPUS_TEXT]

/** The characters of the corpus, sorted: token i is CHARS[i]. */
export const CHARS: readonly string[] = [...new Set(STREAM)].sort()
const INDEX = new Map(CHARS.map((c, i) => [c, i]))

/** A character as shown in a chart label (space and newline made visible). */
export const showChar = (c: string) => (c === ' ' ? '␣' : c === '\n' ? '⏎' : c)

/** Characters to ids, dropping characters outside the corpus. */
export const encode = (text: string): number[] =>
  [...text].map((c) => INDEX.get(c)).filter((i): i is number => i !== undefined)

/** Ids to text. */
export const decode = (ids: readonly number[]): string => ids.map((i) => CHARS[i] ?? '').join('')

const TOKENIZER: Tokenizer = { vocabSize: CHARS.length, encode, decode }

/** The model's next-character log-probabilities after a context, renormalised over CHARS. */
function nextLogits(model: NgramModel, column: readonly number[], context: readonly string[]): number[] {
  const p = model.distribution(context)
  let total = 0
  for (const j of column) total += p[j] ?? 0
  return column.map((j) => Math.log((p[j] ?? 0) / total))
}

const rows = (tokens: TokenBatch): number[][] =>
  Array.isArray(tokens) ? tokens.map((r) => [...r]) : (toArray(tokens as Value) as number[][])

const cache = new Map<number, LanguageModel<number[]>>()

/**
 * The character Kneser–Ney model of the given order as a language model. Its cache is the tokens fed so far, so
 * decoding asks only for the new positions. Models are built once per order.
 *
 * @param order - The n-gram order n (the context is the last n − 1 characters).
 * @returns The language model.
 */
export function characterModel(order: number): LanguageModel<number[]> {
  const known = cache.get(order)
  if (known) return known
  const model = ngramModel([STREAM], { order })
  // The model's vocabulary position of each character, in CHARS order.
  const column = CHARS.map((c) => model.vocabulary.indexOf(c))
  const score = (row: readonly number[], from: number): number[][] =>
    row.slice(from).map((_, k) =>
      nextLogits(
        model,
        column,
        row.slice(0, from + k + 1).map((i) => CHARS[i] ?? ''),
      ),
    )
  const lm: LanguageModel<number[]> = {
    tokenizer: TOKENIZER,
    vocabSize: CHARS.length,
    logits: (tokens) => tensor(rows(tokens).map((row) => score(row, 0))),
    initCache: () => [],
    step: (tokens, fed) => {
      const all = [...fed, ...(rows(tokens)[0] ?? [])]
      return { logits: tensor([score(all, fed.length)]), cache: all }
    },
  }
  cache.set(order, lm)
  return lm
}

/**
 * The loss at every position of a text under the character model of the given order, from one call of `logits`:
 * the negative log-probability, in nats, of each character after the first given the characters before it.
 *
 * @param order - The n-gram order.
 * @param text - The text (characters outside the corpus are dropped).
 * @returns The predicted characters and their losses.
 */
export function nextCharacterLosses(order: number, text: string): { chars: string[]; nats: number[] } {
  const ids = encode(text)
  const logits = (toArray(characterModel(order).logits([ids])) as number[][][])[0] ?? []
  const chars: string[] = []
  const nats: number[] = []
  for (let t = 0; t + 1 < ids.length; t++) {
    const next = ids[t + 1] ?? 0
    chars.push(CHARS[next] ?? '')
    nats.push(-(logits[t]?.[next] ?? Number.NEGATIVE_INFINITY))
  }
  return { chars, nats }
}
