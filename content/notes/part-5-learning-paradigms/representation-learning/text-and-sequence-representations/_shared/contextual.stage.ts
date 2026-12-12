/**
 * A tiny masked language model on the sense corpus (contextual-word-embeddings figure). An embedding table and a stack
 * of omai-engine `TransformerEncoderLayer`s (post-norm, two heads, no dropout) read six-word bags; the sentences have
 * no order, so the model has no position embeddings and its layer 0 is exactly the static word vector. Training is
 * minibatch Adam (`valueAndGrad`, `adam`) on BERT's masked-word loss: the engine's `maskTokens` chooses one position per
 * sentence and replaces it by [MASK] with probability 0.8, by a random word with probability 0.1 or keeps it, and a
 * linear read-out predicts it (`crossEntropy` with `ignoreIndex`). On held-out sentences, every layer's vectors of the ambiguous words are scored
 * with Ethayarajh's (2019) measures: self-similarity, the anisotropy baseline and the maximum explainable variance,
 * plus a nearest-centroid probe for the sense.
 */

import { valueAndGrad } from 'omai-engine/autodiff'
import { maskTokens } from 'omai-engine/data'
import { crossEntropy } from 'omai-engine/losses'
import { Embedding, functional, Linear, TransformerEncoderLayer, type Params } from 'omai-engine/nn'
import { svdvals } from 'omai-engine/numerics/linalg'
import { adam, applyUpdates } from 'omai-engine/optim'
import { foldIn, keyFromPath } from 'omai-engine/random'
import { reshape, tensor, toArray, toFlat, type Value } from 'omai-engine/tensor'
import { SENSE_TOPICS, senseCorpus, senseVocabulary, uniformStream, type SenseSentence } from './corpora'
import { cosine, meanPairwiseCosine, nearestCentroidAccuracy, principalPlane } from './geometry'

export interface ContextualInput {
  readonly layers: number
  readonly dimension: number
  readonly steps: number
  /** Topic words per six-word sentence (1 to 5); the rest are function words. */
  readonly contextWords: number
  readonly seed: number
}

/** The read-outs of one ambiguous word at one layer. */
export interface LayerReadout {
  /** Leave-one-out accuracy of a nearest-centroid probe for the sense (0.5 is chance). */
  readonly senseAccuracy: number
  /** Mean cosine between the word's vectors in different sentences. */
  readonly selfSimilarity: number
  /** Share of the squared singular values of the word's occurrence matrix in the first: how much one vector explains. */
  readonly explainedByOne: number
  /** The occurrences in the first two principal components (all at the origin at layer 0). */
  readonly plane: number[][]
}

export interface ContextualResult {
  /** The ambiguous words, in the order of `perWord`. */
  readonly words: string[]
  /** perWord[w][layer]: layer 0 is the static embedding, layer l the output of encoder layer l. */
  readonly perWord: LayerReadout[][]
  /** The sense (0 or 1, the order of the word's topics in SENSE_TOPICS) of every occurrence of each word. */
  readonly senses: number[][]
  /** Mean cosine between the vectors of two random token occurrences, per layer (Ethayarajh's anisotropy baseline). */
  readonly anisotropy: number[]
  /** The masked-word training loss every 10 steps. */
  readonly losses: number[]
}

const mean = (x: readonly number[]): number => x.reduce((a, b) => a + b, 0) / Math.max(1, x.length)

const BATCH = 32
const HEADS = 2
const RATE = 0.01
const TRAIN_SENTENCES = 1200
const HELD_OUT = 400

export function contextualEmbeddings(input: ContextualInput, progress: (fraction: number) => void): ContextualResult {
  const vocabulary = senseVocabulary()
  const id = new Map(vocabulary.map((w, i) => [w, i]))
  const V = vocabulary.length
  const D = input.dimension
  const L = input.layers
  const encode = (s: SenseSentence): number[] => s.tokens.map((w) => id.get(w) as number)
  const train = senseCorpus(TRAIN_SENTENCES, input.seed, 0, input.contextWords).map(encode)
  const heldOut = senseCorpus(HELD_OUT, input.seed, 1, input.contextWords)
  const T = train[0]?.length ?? 6

  const embed = functional(new Embedding(V, D))
  const blocks = Array.from({ length: L }, () =>
    functional(new TransformerEncoderLayer(D, HEADS, { dimFeedforward: 2 * D, dropout: 0, batchFirst: true })),
  )
  const readOut = functional(new Linear(D, V))
  const root = keyFromPath(input.seed, 41)
  type Model = { embed: Params; blocks: Params[]; readOut: Params }
  let params: Model = {
    embed: embed.init(foldIn(root, 0)),
    blocks: blocks.map((b, i) => b.init(foldIn(root, 10 + i))),
    readOut: readOut.init(foldIn(root, 1)),
  }
  /** Every layer's vectors: hidden[0] the embeddings, hidden[l] the output of block l, each [B, T, D]. */
  const hidden = (p: Model, ids: Value): Value[] => {
    const out = [embed.apply(p.embed, ids)]
    for (let l = 0; l < L; l++) out.push(blocks[l]?.apply(p.blocks[l] as Params, out[l] as Value) as Value)
    return out
  }
  const optimiser = adam({ learningRate: RATE })
  let state = optimiser.init(params)
  const u = uniformStream(input.seed, 42)
  const losses: number[] = []
  for (let step = 0; step < input.steps; step++) {
    const sentences = Array.from({ length: BATCH }, () => train[Math.floor(u() * train.length)] ?? [])
    const masked = maskTokens(
      tensor(sentences, { dtype: 'int32' }),
      { rate: 0, perSequence: 1, maskId: 0, vocabulary: V },
      foldIn(root, 1000 + step),
    )
    const ids = masked.input
    const y = reshape(masked.targets, [BATCH * T])
    const loss = (p: Model): Value => {
      const h = hidden(p, ids)[L] as Value
      return crossEntropy(reshape(readOut.apply(p.readOut, h), [BATCH * T, V]), y, { ignoreIndex: -1 })
    }
    const { value, grad } = valueAndGrad(loss)(params)
    const update = optimiser.update(grad, state, params)
    state = update.state
    params = applyUpdates(params, update.updates) as Model
    if (step % 10 === 0) losses.push(toFlat(value)[0] as number)
    if (step % 25 === 0) progress((0.9 * step) / Math.max(1, input.steps))
  }

  // Held-out read-outs: every layer's vectors of every token, unmasked.
  const heldIds = heldOut.map(encode)
  const layersOut = hidden(params, tensor(heldIds, { dtype: 'int32' })).map((h) => toArray(h) as number[][][])

  const words = [...new Set(SENSE_TOPICS.map((t) => t.ambiguous))]
  const senses: number[][] = []
  const perWord = words.map((word) => {
    const topics = SENSE_TOPICS.map((t, i) => (t.ambiguous === word ? i : -1)).filter((i) => i >= 0)
    const where: [number, number][] = []
    const sense: number[] = []
    heldOut.forEach((s, i) =>
      s.tokens.forEach((w, t) => {
        if (w === word) {
          where.push([i, t])
          sense.push(topics.indexOf(s.topic))
        }
      }),
    )
    senses.push(sense)
    return layersOut.map((h, layer): LayerReadout => {
      const z = where.map(([i, t]) => h[i]?.[t] ?? [])
      const sv = toFlat(svdvals(tensor(z))) as number[]
      const total = sv.reduce((a, s) => a + s * s, 0)
      return {
        // At layer 0 every occurrence has the same vector, so the best a probe can do is guess the commoner sense.
        senseAccuracy: layer === 0 ? Math.max(mean(sense), 1 - mean(sense)) : nearestCentroidAccuracy(z, sense),
        selfSimilarity: meanPairwiseCosine(z),
        explainedByOne: total > 0 ? (sv[0] ?? 0) ** 2 / total : Number.NaN,
        plane: layer === 0 ? z.map(() => [0, 0]) : principalPlane(z),
      }
    })
  })

  // Anisotropy: 400 random pairs of token occurrences in different held-out sentences.
  const v = uniformStream(input.seed, 43)
  const pairs = Array.from({ length: 400 }, () => {
    const i = Math.floor(v() * HELD_OUT)
    const j = (i + 1 + Math.floor(v() * (HELD_OUT - 1))) % HELD_OUT
    return [i, Math.floor(v() * T), j, Math.floor(v() * T)] as const
  })
  const anisotropy = layersOut.map(
    (h) => pairs.reduce((a, [i, s, j, t]) => a + cosine(h[i]?.[s] ?? [], h[j]?.[t] ?? []), 0) / pairs.length,
  )
  progress(1)
  return { words, perWord, senses, anisotropy, losses }
}
