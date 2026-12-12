/**
 * Count-based against predictive word vectors on the planted noun corpus (word-embeddings figure): the rank-d SVD of
 * the shifted positive PMI matrix (omai-engine `ppmiEmbedding`) and skip-gram with k negatives trained by word2vec's
 * own SGD (omai-engine `trainWord2vec`), each read out by topic purity of nearest neighbours, singular-to-plural
 * analogies over every pair of nouns, and a view of the 30 noun vectors by principal components. For skip-gram it also
 * returns its dot products against the shifted PMI that Levy and Goldberg's analysis says they converge to.
 */

import { analogyAccuracy, neighbourPurity, ppmiEmbedding, trainWord2vec } from 'omai-engine/embedding'
import { keyFromPath } from 'omai-engine/random'
import { cooccurrence, nearestWords, pmi, type WordMatrix } from 'omai-engine/text'
import { PLANTED_TOPICS, plantedNounCorpus, plantedTopicOf, pluralAnalogies } from './corpora'
import { principalPlane } from './geometry'

/** The settings of one comparison. */
export interface WordVectorsInput {
  readonly window: number
  readonly dimension: number
  /** Negatives per pair of skip-gram, and the shift log k of the PPMI matrix. */
  readonly negatives: number
  readonly epochs: number
  readonly seed: number
}

/** The read-outs of one embedding method. */
export interface MethodReadout {
  /** The 30 nouns (singular then plural of each noun, topic by topic) in the first two principal components. */
  readonly plane: number[][]
  /** Share of each noun's 4 nearest nouns in its topic. */
  readonly purity: number
  /** Share of singular-to-plural analogies a : a' :: b : ? answered b' by 3CosAdd over the whole vocabulary. */
  readonly analogy: number
  /** The same questions answered by the nearest plural noun to b alone, ignoring a and a'. */
  readonly baseline: number
}

export interface WordVectorsResult {
  readonly ppmi: MethodReadout
  readonly sgns: MethodReadout
  /** Shifted PMI, PMI(w, c) - log k with the context distribution to the 0.75, of noun-context pairs seen together. */
  readonly shiftedPmi: number[]
  /** Skip-gram's word-context dot products for the same pairs. */
  readonly dots: number[]
  readonly tokens: number
  readonly questions: number
}

const NOUNS = PLANTED_TOPICS.flatMap((t) => t.nouns.flatMap((n) => [n.singular, n.plural]))
const PLURALS = PLANTED_TOPICS.flatMap((t) => t.nouns.map((n) => n.plural))

function readout(vectors: WordMatrix): MethodReadout {
  const index = new Map(vectors.words.map((w, i) => [w, i]))
  const rows = NOUNS.map((w) => Array.from(vectors.rows[index.get(w) ?? 0] ?? []))
  const questions = pluralAnalogies()
  // Baseline: the plural noun nearest to b, never b itself (Linzen 2016's "only-b" check).
  const plurals: WordMatrix = {
    words: [...PLURALS, ...NOUNS.filter((w) => !PLURALS.includes(w))],
    rows: [...PLURALS, ...NOUNS.filter((w) => !PLURALS.includes(w))].map(
      (w) => vectors.rows[index.get(w) ?? 0] as Float64Array,
    ),
  }
  let hits = 0
  for (const [, , b, answer] of questions) {
    const near = nearestWords(plurals, b, NOUNS.length - 1).find((n) => PLURALS.includes(n.word))
    if (near?.word === answer) hits++
  }
  const nounVectors: WordMatrix = { words: NOUNS, rows: rows.map((r) => Float64Array.from(r)) }
  return {
    plane: principalPlane(rows),
    purity: neighbourPurity(nounVectors, plantedTopicOf(), 4),
    analogy: analogyAccuracy(vectors, questions).accuracy,
    baseline: hits / questions.length,
  }
}

export function wordVectors(input: WordVectorsInput, progress: (fraction: number) => void): WordVectorsResult {
  const sentences = plantedNounCorpus(1500, input.seed)
  const k = input.negatives
  const ppmiVectors = ppmiEmbedding(sentences, {
    window: input.window,
    dimension: input.dimension,
    shift: k,
    alpha: 0.75,
    power: 0.5,
  })
  progress(0.1)
  const model = trainWord2vec(
    sentences,
    {
      architecture: 'skip-gram',
      window: input.window,
      negatives: k,
      dimension: input.dimension,
      dynamicWindow: false,
      solver: { kind: 'word2vecSgd', epochs: input.epochs, batch: 256 },
      maxSteps: 10_000_000,
    },
    keyFromPath(input.seed, 21),
  )
  progress(0.9)
  const counts = cooccurrence(sentences, { window: input.window })
  const shifted = pmi(counts, { shift: k, alpha: 0.75 })
  const at = new Map(model.words.map((w, i) => [w, i]))
  const shiftedPmi: number[] = []
  const dots: number[] = []
  for (const w of NOUNS) {
    const i = counts.words.indexOf(w)
    const wi = at.get(w)
    if (i < 0 || wi === undefined) continue
    const v = model.inputVectors[wi] as Float64Array
    counts.words.forEach((c, j) => {
      const ci = at.get(c)
      if ((counts.rows[i]?.[j] ?? 0) <= 0 || ci === undefined) return
      const u = model.outputVectors[ci] as Float64Array
      let dot = 0
      for (let d = 0; d < v.length; d++) dot += (v[d] ?? 0) * (u[d] ?? 0)
      shiftedPmi.push(shifted.rows[i]?.[j] ?? 0)
      dots.push(dot)
    })
  }
  return {
    ppmi: readout(ppmiVectors),
    sgns: readout(model.vectors),
    shiftedPmi,
    dots,
    tokens: sentences.reduce((s, x) => s + x.length, 0),
    questions: pluralAnalogies().length,
  }
}
