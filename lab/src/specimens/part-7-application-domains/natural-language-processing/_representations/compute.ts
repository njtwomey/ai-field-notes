/**
 * The word-representations page's corpus and matrices, composed from omai-engine/text: a seeded corpus of short
 * sentences built from shared frames (animals, food, vehicles, colours, places; each sentence drawn from
 * omai-engine/random), tokens, a frequency-ordered vocabulary (`buildVocabulary`), term–document counts
 * (`countVectorize`) weighted raw, binary, log, tf-idf (`tfidfWeights`) or PPMI (`pmi`), windowed co-occurrence
 * (`cooccurrence`), random indexing (`randomIndexing`), word n-grams (`ngrams`) and character shingles
 * (`characterShingles`); the rank-k vectors by latent semantic analysis (`lsa`), the map by an SVD of the centred
 * unit rows (`svd`), neighbours by cosine (`nearestWords`) and analogies (`analogy`).
 */
import { svd } from 'omai-engine/numerics/linalg'
import { fromCoo, toDense } from 'omai-engine/numerics/sparse'
import { keyFromPath, uniform } from 'omai-engine/random'
import { toArray, toFlat } from 'omai-engine/tensor'
import {
  analogy,
  buildVocabulary,
  caseFold,
  characterShingles,
  cooccurrence,
  countVectorize,
  lsa,
  nearestWords,
  ngrams,
  pmi,
  randomIndexing,
  tfidfWeights,
  wordTokenize,
  type WordMatrix,
} from 'omai-engine/text'

type Rows = number[][]

// ── The corpus ───────────────────────────────────────────────────────────────────────────────────────────────────────

/** One topic's frames. */
interface TopicFrame {
  readonly subjects: readonly (readonly [string, string])[]
  readonly transitive: readonly (readonly [string, string])[]
  readonly objects: readonly string[]
  readonly intransitive: readonly (readonly [string, string])[]
}

/** Each topic's frames: subjects (singular, plural), transitive and intransitive verbs (singular, plural), objects. */
const TOPIC_FRAMES = {
  animals: {
    subjects: [
      ['cat', 'cats'],
      ['dog', 'dogs'],
      ['horse', 'horses'],
      ['cow', 'cows'],
      ['bird', 'birds'],
    ],
    transitive: [
      ['chases', 'chase'],
      ['watches', 'watch'],
      ['bites', 'bite'],
    ],
    objects: ['fish', 'bone', 'grass', 'mouse', 'seed'],
    intransitive: [
      ['sleeps', 'sleep'],
      ['runs', 'run'],
      ['hides', 'hide'],
    ],
  },
  food: {
    subjects: [
      ['cook', 'cooks'],
      ['chef', 'chefs'],
      ['baker', 'bakers'],
      ['waiter', 'waiters'],
    ],
    transitive: [
      ['bakes', 'bake'],
      ['serves', 'serve'],
      ['slices', 'slice'],
      ['stirs', 'stir'],
    ],
    objects: ['bread', 'cake', 'soup', 'pie', 'rice', 'cheese'],
    intransitive: [
      ['eats', 'eat'],
      ['smiles', 'smile'],
    ],
  },
  vehicles: {
    subjects: [
      ['car', 'cars'],
      ['bus', 'buses'],
      ['truck', 'trucks'],
      ['train', 'trains'],
      ['van', 'vans'],
    ],
    transitive: [
      ['carries', 'carry'],
      ['pulls', 'pull'],
      ['tows', 'tow'],
    ],
    objects: ['cargo', 'trailer', 'load', 'crate', 'timber'],
    intransitive: [
      ['stops', 'stop'],
      ['turns', 'turn'],
      ['speeds', 'speed'],
    ],
  },
  colours: {
    subjects: [
      ['painter', 'painters'],
      ['artist', 'artists'],
      ['decorator', 'decorators'],
    ],
    transitive: [
      ['paints', 'paint'],
      ['colours', 'colour'],
      ['dyes', 'dye'],
    ],
    objects: ['wall', 'door', 'canvas', 'fence', 'ceiling'],
    intransitive: [
      ['sketches', 'sketch'],
      ['draws', 'draw'],
    ],
  },
  places: {
    subjects: [
      ['tourist', 'tourists'],
      ['traveller', 'travellers'],
      ['visitor', 'visitors'],
    ],
    transitive: [
      ['visits', 'visit'],
      ['explores', 'explore'],
      ['leaves', 'leave'],
    ],
    objects: ['harbour', 'museum', 'castle', 'cathedral', 'bridge'],
    intransitive: [
      ['arrives', 'arrive'],
      ['wanders', 'wander'],
    ],
  },
} as const satisfies Record<
  string,
  {
    subjects: readonly (readonly [string, string])[]
    transitive: readonly (readonly [string, string])[]
    objects: readonly string[]
    intransitive: readonly (readonly [string, string])[]
  }
>
type TopicName = keyof typeof TOPIC_FRAMES

/** The topics of the generated corpus, in label order. */
export const TOPIC_CORPUS_TOPICS = Object.keys(TOPIC_FRAMES) as TopicName[]
/** Colour words: adjectives in every topic, and the result of the colours topic's verbs ("paints the wall red"). */
const COLOURS = ['red', 'blue', 'green', 'yellow', 'white', 'black']
/** Places: where any topic's intransitive sentences happen. */
const PLACES = ['city', 'town', 'village', 'park', 'market']
/** Determiners and prepositions, the words of no topic. */
const FUNCTION_WORDS = ['the', 'a', 'some', 'in', 'near', 'to']

/** The thirteen pets sentences of the co-occurrence and PMI note's worked example. */
export const PETS = [
  'the cat is a pet',
  'the dog is a pet',
  'we fed the cat',
  'we fed the dog',
  'the vet saw the cat',
  'the vet saw the dog',
  'the cat chased the mouse',
  'the dog chased the cat',
  'the mouse ate the cheese',
  'the mouse ate the grain',
  'we ate the cheese',
  'the cat slept',
  'the dog slept',
]

/**
 * Seeded sentences from shared frames: each sentence's topic is drawn uniformly; a determiner, sometimes a colour,
 * the subject in either number, then (60%) a transitive verb and an object (a colour after it in the colours topic)
 * or (40%) an intransitive verb, often with a preposition and a place. Sentence k uses only the key for (seed, k), so
 * a longer corpus extends a shorter one. Labels are each sentence's topic; `wordTopics` gives every word's.
 */
export function topicCorpus(seed: number, sentences: number) {
  const documents: string[] = []
  const labels: number[] = []
  const at = <T>(xs: readonly T[], u: number): T => xs[Math.min(xs.length - 1, Math.floor(u * xs.length))]
  for (let k = 0; k < sentences; k++) {
    const u = toFlat(uniform(keyFromPath(seed, 'lab/topic-corpus', k), [16]))
    const t = Math.min(TOPIC_CORPUS_TOPICS.length - 1, Math.floor(u[0] * TOPIC_CORPUS_TOPICS.length))
    const name = TOPIC_CORPUS_TOPICS[t]
    const f: TopicFrame = TOPIC_FRAMES[name]
    const plural = u[1] < 0.35
    const subject = at(f.subjects, u[2])
    const words = [u[3] < 0.7 ? 'the' : plural ? 'some' : 'a']
    if (u[4] < 0.2) words.push(at(COLOURS, u[5]))
    words.push(plural ? subject[1] : subject[0])
    if (u[6] < 0.6) {
      words.push(at(f.transitive, u[7])[plural ? 1 : 0], 'the')
      if (u[8] < 0.2 && name !== 'colours') words.push(at(COLOURS, u[9]))
      words.push(at(f.objects, u[10]))
      if (name === 'colours') words.push(at(COLOURS, u[9]))
    } else {
      words.push(at(f.intransitive, u[11])[plural ? 1 : 0])
      if (u[12] < 0.7) words.push(at(['in', 'near', 'to'], u[13]), 'the', at(PLACES, u[14]))
    }
    documents.push(words.join(' '))
    labels.push(t)
  }
  const wordTopics: Record<string, string> = {}
  for (const w of FUNCTION_WORDS) wordTopics[w] = 'function'
  for (const n of TOPIC_CORPUS_TOPICS) {
    const f = TOPIC_FRAMES[n]
    for (const w of [...f.subjects.flat(), ...f.transitive.flat(), ...f.objects, ...f.intransitive.flat()])
      wordTopics[w] = n
  }
  for (const w of COLOURS) wordTopics[w] = 'colours'
  for (const w of PLACES) wordTopics[w] = 'places'
  return { documents, labels, wordTopics }
}

/** Words and numbers of a case-folded text (apostrophes kept inside words). */
export const tokensOf = (doc: string): string[] => wordTokenize(caseFold(doc), /[\p{L}\p{N}']+/gu)

// ── The matrices ─────────────────────────────────────────────────────────────────────────────────────────────────────

export type MatrixWeighting = 'raw' | 'binary' | 'log' | 'tfidf' | 'ppmi'

/** Dense rows as a CSR matrix (its non-zero entries). */
function csrOf(rows: Rows) {
  const r: number[] = []
  const c: number[] = []
  const v: number[] = []
  rows.forEach((row, i) =>
    row.forEach((x, j) => {
      if (x !== 0) {
        r.push(i)
        c.push(j)
        v.push(x)
      }
    }),
  )
  return fromCoo(r, c, v, [rows.length, rows[0]?.length ?? 0])
}

/**
 * Weigh a count matrix whose rows are the units (documents, or words as contexts): raw counts, presence, log(1 + c),
 * tf-idf over the rows (scikit-learn's smoothed idf, rows l2-normalised) or positive PMI.
 */
export function weigh(rows: Rows, weighting: MatrixWeighting): Rows {
  switch (weighting) {
    case 'raw':
      return rows
    case 'binary':
      return rows.map((r) => r.map((x) => (x > 0 ? 1 : 0)))
    case 'log':
      return rows.map((r) => r.map((x) => Math.log1p(x)))
    case 'tfidf':
      return toArray(toDense(tfidfWeights(csrOf(rows)))) as Rows
    case 'ppmi':
      return pmi(
        { words: rows.map((_, i) => String(i)), rows: rows.map((r) => Float64Array.from(r)) },
        {
          positive: true,
        },
      ).rows.map((r) => Array.from(r, (x) => (Number.isFinite(x) ? x : 0)))
  }
}

const transposeRows = (m: Rows): Rows => (m[0] ?? []).map((_, j) => m.map((r) => r[j]))

/** A frequency-ordered vocabulary of token lists (ties by code point). */
export const vocabularyOf = (lists: readonly (readonly string[])[]) =>
  buildVocabulary(lists as string[][], { order: 'frequency' }).tokens

/** Item-by-feature counts of token lists over a fixed feature list (scikit-learn's CountVectorizer). */
export function bagOf(lists: readonly (readonly string[])[], features: readonly string[], binary = false): Rows {
  const { matrix } = countVectorize(
    lists.map((_, i) => String(i)),
    { analyzer: (s) => lists[Number(s)] ?? [], vocabulary: features, binary },
  )
  return toArray(toDense(matrix)) as Rows
}

/** The term–document matrix (terms as rows) of token lists over a vocabulary, weighted over the documents. */
export const termDocument = (docs: readonly (readonly string[])[], vocab: readonly string[], w: MatrixWeighting) =>
  transposeRows(weigh(bagOf(docs, vocab), w))

/** Rows of a word matrix in the vocabulary's order (words missing from it get zero rows). */
function inOrder(m: WordMatrix, vocab: readonly string[], width: number, columns: boolean): Rows {
  const at = new Map(m.words.map((w, i) => [w, i]))
  const cols = columns ? vocab.map((w) => at.get(w) ?? -1) : null
  return vocab.map((w) => {
    const r = m.rows[at.get(w) ?? -1]
    if (!r) return new Array<number>(width).fill(0)
    return cols ? cols.map((j) => (j < 0 ? 0 : (r[j] ?? 0))) : Array.from(r)
  })
}

/** The word–context co-occurrence matrix within a symmetric window, uniform or 1/distance, weighted per word. */
export function termTerm(
  docs: readonly (readonly string[])[],
  vocab: readonly string[],
  o: { window: number; distance: 'uniform' | 'harmonic'; weighting: MatrixWeighting },
): Rows {
  const m = cooccurrence(docs, { window: o.window, weighting: o.distance })
  return weigh(inOrder(m, vocab, vocab.length, true), o.weighting)
}

/** Random-indexing context vectors (sparse ternary index vectors summed over a symmetric window). */
export function randomIndexRows(
  docs: readonly (readonly string[])[],
  vocab: readonly string[],
  o: { dimensions: number; nonZeros: number; window: number },
): Rows {
  const m = randomIndexing(docs, keyFromPath(0, 'lab/representations/random-indexing'), {
    dimension: o.dimensions,
    nonzeros: o.nonZeros,
    window: o.window,
  })
  return inOrder(m, vocab, o.dimensions, false)
}

/** Each document's word n-grams (joined by spaces). */
export const wordNgrams = (docs: readonly (readonly string[])[], n: number) =>
  docs.map((d) => (d.length >= n ? ngrams(d, n).map((g) => g.join(' ')) : []))

/** Each document's character k-shingles. */
export const shinglesOf = (docs: readonly string[], k: number) => docs.map((d) => [...characterShingles(d, k)])

// ── Spectra, vectors and maps ────────────────────────────────────────────────────────────────────────────────────────

/**
 * Latent semantic analysis of a matrix up to K components (`lsa`): the rank-K item vectors U_K S_K (the first k
 * entries of each row are the rank-k vectors), the singular values, and each one's share of ‖A‖²_F.
 */
export function spectrum(rows: Rows, K: number) {
  const r = lsa(rows, K)
  let total = 0
  for (const row of rows) for (const x of row) total += x * x
  return {
    vectors: r.documents.map((v) => Array.from(v)),
    values: r.singularValues,
    energy: r.singularValues.map((s) => (total > 0 ? (s * s) / total : 0)),
  }
}

/** A plane map of vectors by their cosine geometry: unit rows, centred, on their top two principal axes (`svd`). */
export function cosineMap(rows: Rows): { x: number[]; y: number[] } {
  const unit = rows.map((r) => {
    const n = Math.hypot(...r)
    return r.map((v) => (n > 0 ? v / n : 0))
  })
  const d = unit[0]?.length ?? 0
  const mean = Array.from({ length: d }, (_, j) => unit.reduce((s, r) => s + r[j], 0) / Math.max(1, unit.length))
  const centred = unit.map((r) => r.map((v, j) => v - mean[j]))
  if (d < 2) return { x: centred.map((r) => r[0] ?? 0), y: centred.map(() => 0) }
  const { u, s } = svd(centred)
  const U = toArray(u) as Rows
  const S = toFlat(s)
  return { x: U.map((r) => (r[0] ?? 0) * (S[0] ?? 0)), y: U.map((r) => (r[1] ?? 0) * (S[1] ?? 0)) }
}

const wordMatrix = (rows: Rows, names: readonly string[]): WordMatrix => ({
  words: names,
  rows: rows.map((r) => Float64Array.from(r)),
})

/** The `count` items nearest item `i` by cosine, as indices. */
export function neighbours(rows: Rows, i: number, count: number): { index: number; cosine: number }[] {
  const names = rows.map((_, k) => String(k))
  return nearestWords(wordMatrix(rows, names), String(i), count).map((w) => ({
    index: Number(w.word),
    cosine: w.similarity,
  }))
}

/** Answers to a − b + c by 3CosAdd (the three inputs excluded), best first. */
export function offsetAnalogy(rows: Rows, words: readonly string[], a: string, b: string, c: string, count: number) {
  // omai's analogy(b′, a′, c) completes b′ : a′ :: c : ?, the word nearest â′ − b̂′ + ĉ.
  return analogy(wordMatrix(rows, words), b, a, c, { topn: count }).map((w) => ({
    word: w.word,
    cosine: w.similarity,
  }))
}
