/**
 * fastText against word-level skip-gram on the morphology corpus (subword-and-character-representations figure): both
 * trained by omai-engine `trainWord2vec` with word2vec's own SGD, fastText with hashed character n-grams of each
 * word (`subwords`), and every query word embedded by `subwordVector` (the mean of its n-gram rows when the word was
 * never seen). For each query: its n-grams, how many of them occur in training words, and its nearest training forms.
 */

import { subwordVector, trainWord2vec } from 'omai-engine/embedding'
import { keyFromPath } from 'omai-engine/random'
import { fastTextNgrams } from 'omai-engine/text'
import { inflect, MORPH_GROUPS, MORPH_SUFFIXES, morphologyCorpus, parseForm } from './corpora'
import { cosine, principalPlane } from './geometry'

export interface SubwordInput {
  readonly minn: number
  readonly maxn: number
  readonly dimension: number
  readonly epochs: number
  readonly seed: number
  /** The query words, each with the stem it was made from (a misspelling or a new derivation names its intended stem). */
  readonly queries: readonly { readonly word: string; readonly stem: string }[]
}

/** One neighbour of a query: the training form, its cosine similarity and its relation to the query's stem. */
export interface Neighbour {
  readonly word: string
  readonly cosine: number
  /** 0 the same stem as the query, 1 another stem of the same group, 2 anything else. */
  readonly relation: number
}

export interface QueryReadout {
  readonly word: string
  readonly ngrams: string[]
  /** How many of the query's n-grams occur in some training word. */
  readonly seen: number
  /** The 8 nearest training forms under fastText. */
  readonly neighbours: Neighbour[]
  /** Whether word-level skip-gram has a vector for the query. */
  readonly inVocabulary: boolean
  /** The query in the principal plane of the fastText form vectors. */
  readonly at: [number, number]
}

export interface SubwordResult {
  /** The training forms (every inflected stem that appears), with their group and suffix index. */
  readonly forms: { word: string; group: number; suffix: number }[]
  /** The forms in the first two principal components of their fastText vectors. */
  readonly plane: number[][]
  readonly queries: QueryReadout[]
  /** fastText input rows used: words plus n-gram buckets. */
  readonly buckets: number
}

const BUCKETS = 4000

export function subwordVectors(input: SubwordInput, progress: (fraction: number) => void): SubwordResult {
  const sentences = morphologyCorpus(1500, input.seed)
  const model = trainWord2vec(
    sentences,
    {
      architecture: 'skip-gram',
      window: 6,
      negatives: 5,
      dimension: input.dimension,
      dynamicWindow: false,
      subwords: { minn: input.minn, maxn: input.maxn, buckets: BUCKETS },
      solver: { kind: 'word2vecSgd', epochs: input.epochs, batch: 256 },
      maxSteps: 10_000_000,
    },
    keyFromPath(input.seed, 31),
  )
  progress(0.9)
  const vocabulary = new Set(model.words)
  const forms: { word: string; group: number; suffix: number }[] = []
  MORPH_GROUPS.forEach((g, gi) =>
    g.stems.forEach((s) =>
      MORPH_SUFFIXES.forEach((x, xi) => {
        const word = inflect(s.stem, x.suffix)
        if (vocabulary.has(word)) forms.push({ word, group: gi, suffix: xi })
      }),
    ),
  )
  // Centre on the mean form vector before comparing: skip-gram vectors share a large common direction (every word
  // predicts the same frequent contexts), which pushes all raw cosines towards 1 (Mu, Bhat and Viswanath, 2018).
  const raw = forms.map((f) => Array.from(subwordVector(model, f.word) ?? []))
  const d = input.dimension
  const mean = new Array<number>(d).fill(0)
  for (const v of raw) for (let j = 0; j < d; j++) mean[j] += (v[j] ?? 0) / raw.length
  const centre = (v: ArrayLike<number>): number[] => Array.from({ length: d }, (_, j) => (v[j] ?? 0) - (mean[j] ?? 0))
  const formVectors = raw.map(centre)
  const plane = principalPlane(formVectors)
  // Place a query on the same plane: the plane is a linear map of the centred vectors, recovered axis by axis.
  const axes = [0, 1].map((k) => {
    // Axis k as the direction w with plane[i][k] = (v_i - mean) . w: w = sum_i plane[i][k] (v_i - mean) / sum_i plane[i][k]^2.
    const w = new Array<number>(d).fill(0)
    let ss = 0
    formVectors.forEach((v, i) => {
      const p = plane[i]?.[k] ?? 0
      ss += p * p
      for (let j = 0; j < d; j++) w[j] += p * (v[j] ?? 0)
    })
    return w.map((x) => (ss > 0 ? x / ss : 0))
  })
  const trainingGrams = new Set(forms.flatMap((f) => fastTextNgrams(f.word, input.minn, input.maxn)))
  for (const s of sentences)
    for (const w of s) for (const g of fastTextNgrams(w, input.minn, input.maxn)) trainingGrams.add(g)
  const queries = input.queries.map(({ word, stem }): QueryReadout => {
    const v = centre(subwordVector(model, word) ?? new Float64Array(d))
    const group = MORPH_GROUPS.findIndex((g) => g.stems.some((s) => s.stem === stem))
    const neighbours = forms
      .filter((f) => f.word !== word)
      .map((f) => ({ f, c: cosine(v, formVectors[forms.indexOf(f)] ?? []) }))
      .sort((a, b) => b.c - a.c)
      .slice(0, 8)
      .map(({ f, c }) => {
        const p = parseForm(f.word)
        const relation = p?.stem === stem ? 0 : p?.group === group ? 1 : 2
        return { word: f.word, cosine: c, relation }
      })
    const ngrams = fastTextNgrams(word, input.minn, input.maxn)
    const at = axes.map((w) => w.reduce((s, wj, j) => s + wj * (v[j] ?? 0), 0)) as [number, number]
    return {
      word,
      ngrams,
      seen: ngrams.filter((g) => trainingGrams.has(g)).length,
      neighbours,
      inVocabulary: vocabulary.has(word),
      at,
    }
  })
  return { forms, plane, queries, buckets: BUCKETS }
}
