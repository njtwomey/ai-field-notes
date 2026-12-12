/**
 * The decoding specimens' models, composed from omai-engine calls: the nursery-rhyme corpus (`nurseryRhymes`,
 * lower-cased, rhymes joined by newlines) as characters, a character tokenizer over its alphabet, Kneser-Ney character
 * n-gram models (`ngramModel`) wrapped as a `LanguageModel` (a newline is the model's end of a rhyme), and a tiny
 * GPT (`blocks.TransformerLM`) trained by `fitAlgorithm` on windows of the corpus, also wrapped as a
 * `LanguageModel`. The training run is plain data, so it crosses from the worker as it is.
 */
import { xy } from 'omai-engine/data'
import { nurseryRhymes } from 'omai-engine/datasets'
import { crossEntropy } from 'omai-engine/losses'
import {
  blocks,
  characterTokenizer,
  fitAlgorithm,
  type LanguageModel,
  type Module,
  type Params,
  type TokenBatch,
} from 'omai-engine/nn'
import { adam } from 'omai-engine/optim'
import { keyFromPath } from 'omai-engine/random'
import { cast, isValue, ravel, reshape, tensor, toArray, type Value } from 'omai-engine/tensor'
import { ngramModel } from 'omai-engine/text'
import { iterate } from 'omai-engine/trace'

/** The corpus: every rhyme lower-cased, joined by newlines. */
export const TEXT = (nurseryRhymes().documents ?? []).map((d) => d.toLowerCase()).join('\n')
/** The characters of the corpus, sorted; token k is ALPHABET[k]. */
export const ALPHABET = [...new Set(TEXT)].sort().join('')
export const TOKENIZER = characterTokenizer(ALPHABET)
export const V = TOKENIZER.vocabSize
/** The corpus as token ids. */
export const IDS = TOKENIZER.encode(TEXT)
/** A character as drawn in a strip or on an axis. */
export const show = (c: string | undefined) => (c === ' ' ? '␣' : c === '\n' ? '⏎' : (c ?? ''))
/** The character of token k. */
export const charOf = (k: number) => ALPHABET[k] ?? ''

/** Rows of a token batch as plain arrays. */
const rowsOf = (tokens: TokenBatch): number[][] =>
  isValue(tokens) ? (toArray(tokens) as number[][]) : tokens.map((r) => [...r])

/** A character n-gram model as a language model, with the model itself (for its perplexity). */
export function ngramLanguageModel(order: number): LanguageModel<readonly number[]> {
  const rhymes = TEXT.split('\n').map((r) => [...r])
  const model = ngramModel(rhymes, { order, smoothing: 'kneser-ney' })
  // Each token's index in the model's vocabulary; a newline is the model's end of a rhyme.
  const index = [...ALPHABET].map((c) => model.vocabulary.indexOf(c === '\n' ? model.eos : c))
  /** Log-probabilities of every token after a history: the context is the rhyme so far (after the last newline). */
  const next = (history: readonly number[]): number[] => {
    let start = history.length
    while (start > 0 && charOf(history[start - 1] ?? 0) !== '\n') start--
    const context = history.slice(start).map(charOf)
    const p = model.distribution(context)
    return index.map((i) => Math.log(i >= 0 ? (p[i] ?? 0) : 0))
  }
  /** The logits after each new token, given the tokens before them. */
  const rows = (before: readonly number[], fresh: readonly number[]): number[][] =>
    fresh.map((_, t) => next([...before, ...fresh.slice(0, t + 1)]))
  return {
    tokenizer: TOKENIZER,
    vocabSize: V,
    logits: (tokens) => tensor(rowsOf(tokens).map((r) => rows([], r))),
    initCache: () => [],
    step: (tokens, cache) => {
      const fresh = rowsOf(tokens)[0] ?? []
      return { logits: tensor([rows(cache, fresh)]), cache: [...cache, ...fresh] }
    },
  }
}

// ── The tiny GPT ─────────────────────────────────────────────────────────────────────────────────────────────────────

/** The GPT's shape: width 32, two blocks of two heads, windows of 32 characters. */
export const GPT = { dim: 32, layers: 2, heads: 2, window: 32, batch: 16, stride: 4, learningRate: 0.003 } as const

/** The GPT module (its initial parameters from `seed`). */
export const gptModule = (seed: number) =>
  new blocks.TransformerLM(V, GPT.dim, GPT.layers, GPT.heads, { key: keyFromPath(seed, 'lab-gpt') })

/** A trained GPT: its flat parameters and the minibatch loss of every step. */
export interface GptRun {
  readonly steps: number
  readonly seed: number
  readonly theta: number[]
  readonly losses: number[]
}

/** Train the GPT for `steps` minibatches by Adam; yields the share done and returns the run. */
export function* gptRun(input: { readonly steps: number; readonly seed: number }): Generator<number, GptRun> {
  const model = gptModule(input.seed)
  const L = GPT.window
  const starts = Array.from({ length: Math.floor((IDS.length - L - 1) / GPT.stride) }, (_, i) => i * GPT.stride)
  const data = xy(
    starts.map((s) => IDS.slice(s, s + L)),
    starts.map((s) => IDS.slice(s + 1, s + L + 1)),
  )
  const objective = (p: Params, batch: { readonly x: Value; readonly y: Value }): Value => {
    const x = cast(batch.x, 'int32')
    const b = x.shape[0] ?? 0
    const out = model.apply(p, x).output
    return crossEntropy(reshape(out, [b * L, V]), reshape(cast(batch.y, 'int32'), [b * L]))
  }
  const epochs = Math.ceil((input.steps * GPT.batch) / starts.length) + 1
  const losses: number[] = []
  let params = model.params as Params
  const every = Math.max(1, Math.round(input.steps / 50))
  for (const s of iterate(
    // fitAlgorithm takes a Module<Value, Value>; TransformerLM also returns its caches, and the custom objective reads
    // the logits itself, so the run passes it as a plain module (an engine typing gap, noted for the coordinator).
    fitAlgorithm(model as unknown as Module, data, {
      objective,
      optimizer: adam({ learningRate: GPT.learningRate }),
      epochs,
      batchSize: GPT.batch,
      key: keyFromPath(input.seed, 'lab-gpt-batches'),
    }),
    { seed: 0, maxSteps: input.steps },
  )) {
    params = s.state.params
    if (s.t > 0) losses.push(s.state.loss)
    if (s.t % every === 0) yield s.t / input.steps
  }
  return { steps: input.steps, seed: input.seed, theta: Array.from(ravel(params).flat), losses }
}

/** A trained GPT as a language model. */
export function gptLanguageModel(run: GptRun): LanguageModel {
  const model = gptModule(run.seed)
  const params = ravel(model.params as Params).unravel(run.theta)
  return {
    tokenizer: TOKENIZER,
    vocabSize: V,
    logits: (tokens) => {
      const rows = rowsOf(tokens).map((r) => r.slice(-GPT.window))
      return model.apply(params, tensor(rows, { dtype: 'int32' })).output
    },
  }
}
