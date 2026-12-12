/**
 * The retrieval pipeline of the note on retrieval pipelines, run on a small fixed corpus: twenty help-centre articles of
 * a fictional bike-share scheme and twelve questions, each with the words of the article that answer it. Every document
 * is cut into chunks of a given length and overlap, the chunks are ranked by BM25 and by a dense encoder, the two
 * rankings are fused by reciprocal rank fusion, and a question counts as answered at k when a chunk that holds its whole
 * answer is among the k best.
 *
 * BM25, stemming, stop words, tf-idf, latent semantic analysis, reciprocal rank fusion and the hit rate come from
 * omai-engine. `chunkTokens` (fixed-length chunking with overlap) stands in for a missing engine function
 * (OMAI_ENGINE_GAPS.md, working-with-llms-1). The engine's fusion ranks every item of a list, so `fuseRetrieved` fuses
 * one list at a time and adds only the terms of the lists that returned the item. The dense encoder is a stand-in for a trained text encoder: a small table
 * maps words to meaning classes (so that "bicycle" and "bike" agree) and every identifier or number to one class (so
 * that E-17 and E-21 look alike, as they do to an encoder that has not seen them). The encoder is fitted once, on whole
 * articles: tf-idf weights of the classes and a latent semantic analysis of the twenty articles; a chunk or a question
 * is embedded by folding its tf-idf vector into that space.
 */
import { hitRate } from 'omai-engine/metrics'
import { toDense } from 'omai-engine/numerics/sparse'
import { toArray, toFlat } from 'omai-engine/tensor'
import {
  bm25,
  bm25Scores,
  lsa,
  porterStem,
  reciprocalRankFusion,
  stopWords,
  tfidfTransform,
  tfidfVectorize,
} from 'omai-engine/text'

/** One article of the corpus. */
export interface Article {
  readonly title: string
  readonly text: string
}

/** A question, the article that answers it, the words that answer it and the kind of match it needs. */
export interface Question {
  readonly text: string
  readonly doc: number
  readonly answer: string
  readonly kind: QuestionKind
}

/** Lexical questions share words with their answer; paraphrases use other words; identifier questions name a code. */
export type QuestionKind = 'lexical' | 'paraphrase' | 'identifier'

export const ARTICLES: readonly Article[] = [
  {
    title: 'Joining Velo',
    text: 'Velo is the city bike-share scheme. To join, download the app and create an account with an email address. Members choose a plan when they sign up: Day Pass, Monthly or Annual. Your account must be linked to a valid payment card before your first ride. Students can apply for a discount after verifying their university email.',
  },
  {
    title: 'Plans and prices',
    text: 'The Day Pass costs 6 euros and covers unlimited rides of up to 30 minutes for 24 hours. The Monthly plan costs 15 euros and the Annual plan costs 120 euros. Both include rides of up to 45 minutes at no extra charge. Plans renew automatically unless you cancel them in the app.',
  },
  {
    title: 'Late returns',
    text: 'Every ride has an included time that depends on your plan. Rides longer than the included time are charged 2 euros for each extra 15 minutes. The overtime charge is added to your card when the bike is docked. If a station is full, the app gives you 15 free minutes to reach another one.',
  },
  {
    title: 'Unlocking a bike',
    text: 'To unlock a bike, scan the QR code on the handlebar with the app or tap your member card on the dock reader. The dock light turns green and releases the bike within five seconds. If the light turns red, the bike is reserved for maintenance and another bike should be chosen.',
  },
  {
    title: 'Returning a bike',
    text: 'To end a ride, push the bike firmly into any free dock until the light turns green. The app confirms the return within a minute. A ride is not finished until the dock has locked the bike, so wait for the green light before walking away. Code E-21 on the dock means it could not lock the bike; push the bike in again.',
  },
  {
    title: 'Error codes',
    text: "The dock screen shows a code when something goes wrong. Code E-17 means the dock could not read the bike's tag; move the bike to a neighbouring dock. Code E-22 means the payment card was declined. Code E-31 means the dock lost its network connection and will retry automatically.",
  },
  {
    title: 'Electric bikes',
    text: 'Electric bikes have a battery that assists pedalling up to 25 km per hour. A full battery lasts about 60 kilometres. Electric rides cost an extra 0.20 euros per minute on every plan. The battery level is shown in the app before you unlock.',
  },
  {
    title: 'Damage and repairs',
    text: 'If a bike is damaged, report it in the app before you ride and choose another bike. Flat tyres, loose chains and broken lights are repaired by our crew within two days. Riders are not charged for faults that were reported before the ride started.',
  },
  {
    title: 'Lost or stolen bikes',
    text: 'A bike that is not returned within 24 hours is treated as lost. The member is charged a replacement fee of 450 euros, which is refunded if the bike is found. Report a stolen bike to the police and send us the crime reference number.',
  },
  {
    title: 'Accidents and insurance',
    text: 'Every ride includes third-party insurance for damage you cause to other people or property. Injuries to the rider are not covered, so members should hold their own accident insurance. After an accident, call the helpline on 0800 555 012 and keep the bike at the scene if it is safe to do so.',
  },
  {
    title: 'Station map',
    text: 'The station map in the app shows every station with the number of bikes and free docks. Station 42 at the central railway station is the largest, with 60 docks. Stations close to the river fill up quickly in the evening, so check the map before riding there.',
  },
  {
    title: 'Opening hours',
    text: 'Bikes can be rented at any hour, every day of the year. Stations in the park close from midnight to six in the morning, and rides cannot end there at night. Station 17 by the university has 30 docks and stays open all night. During storms the scheme may suspend rentals and the app will show a warning.',
  },
  {
    title: 'Age limits',
    text: 'Members must be at least 16 years old to rent a bike. Riders of 14 or 15 may ride with a parent on a family plan. Child seats cannot be fitted to Velo bikes, and helmets are recommended but not required by law.',
  },
  {
    title: 'Refunds',
    text: 'Refunds are paid back to the card used for the original payment within ten working days. A plan can be refunded in full if it is cancelled within 14 days and no ride was taken. Overtime charges are refunded when a dock fault stopped the bike from locking.',
  },
  {
    title: 'Account security',
    text: 'Choose a password of at least 12 characters and never share your member card. If your card is lost, block it in the app; a replacement card costs 5 euros. Two-step login can be switched on in the security settings.',
  },
  {
    title: 'Group rides',
    text: 'One account can unlock up to four bikes at a time for a group ride. Each bike is charged separately to the account holder. Group rides are not available with the Day Pass. The group plan code B2 gives each rider 60 minutes per ride.',
  },
  {
    title: 'Business accounts',
    text: 'Companies can open a business account and give staff their own member cards. Rides are billed to the company once a month with one invoice. The plan code B3 gives staff 90 minutes per ride instead of the usual 45.',
  },
  {
    title: 'Weather and safety',
    text: 'In heavy rain, brakes take longer to stop the bike, so ride more slowly. Lights switch on automatically when the bike is moving. The bell is on the left handlebar.',
  },
  {
    title: 'Feedback',
    text: 'Send feedback through the app or by email to the support team. Replies are usually sent within two working days. Suggestions for new station locations are reviewed every quarter.',
  },
  {
    title: 'Privacy',
    text: 'Velo stores the start and end station of every ride for twelve months. Location data during a ride is not recorded. Members can download or delete their ride history in the privacy settings.',
  },
]

export const QUESTIONS: readonly Question[] = [
  {
    text: 'What does the Annual plan cost?',
    doc: 1,
    answer: 'The Monthly plan costs 15 euros and the Annual plan costs 120 euros.',
    kind: 'lexical',
  },
  {
    text: 'How do I unlock a bike with the app?',
    doc: 3,
    answer: 'To unlock a bike, scan the QR code on the handlebar with the app',
    kind: 'lexical',
  },
  {
    text: 'How long does an electric bike battery last?',
    doc: 6,
    answer: 'A full battery lasts about 60 kilometres.',
    kind: 'lexical',
  },
  {
    text: 'When are refunds paid back to my card?',
    doc: 13,
    answer: 'Refunds are paid back to the card used for the original payment within ten working days.',
    kind: 'lexical',
  },
  {
    text: 'What happens if my ride runs too long?',
    doc: 2,
    answer: 'Rides longer than the included time are charged 2 euros for each extra 15 minutes.',
    kind: 'paraphrase',
  },
  {
    text: 'Who pays if I hurt myself while riding?',
    doc: 9,
    answer: 'Injuries to the rider are not covered, so members should hold their own accident insurance.',
    kind: 'paraphrase',
  },
  {
    text: 'Minimum age to rent a bicycle',
    doc: 12,
    answer: 'Members must be at least 16 years old to rent a bike.',
    kind: 'paraphrase',
  },
  {
    text: 'Penalty for never bringing a bicycle back',
    doc: 8,
    answer:
      'A bike that is not returned within 24 hours is treated as lost. The member is charged a replacement fee of 450 euros',
    kind: 'paraphrase',
  },
  {
    text: 'dock error E-17',
    doc: 5,
    answer: "Code E-17 means the dock could not read the bike's tag; move the bike to a neighbouring dock.",
    kind: 'identifier',
  },
  {
    text: 'What does E-22 mean?',
    doc: 5,
    answer: 'Code E-22 means the payment card was declined.',
    kind: 'identifier',
  },
  {
    text: 'what is plan B3',
    doc: 16,
    answer: 'The plan code B3 gives staff 90 minutes per ride instead of the usual 45.',
    kind: 'identifier',
  },
  {
    text: 'station 42 docks',
    doc: 10,
    answer: 'Station 42 at the central railway station is the largest, with 60 docks.',
    kind: 'identifier',
  },
]

/** Words: lower case, split on anything but letters, digits and hyphens inside a word. */
export function words(text: string): string[] {
  return text
    .toLowerCase()
    .split(/[^a-z0-9.'-]+/)
    .map((w) => w.replace(/^[.'-]+|[.'-]+$/g, '').replace(/'s$/, ''))
    .filter((w) => w.length > 0)
}

const STOP = new Set(stopWords('sklearn'))

/** Terms for BM25: words without stop words, Porter-stemmed; identifiers and numbers are kept as written. */
export function lexicalTerms(ws: readonly string[]): string[] {
  return ws.filter((w) => !STOP.has(w)).map((w) => (/\d/.test(w) ? w : porterStem(w)))
}

/** Meaning classes of the toy dense encoder: each word in a group maps to the group's first word. */
const SYNONYMS: readonly (readonly string[])[] = [
  ['bike', 'bikes', 'bicycle', 'bicycles', 'cycle', 'cycles'],
  [
    'pay',
    'pays',
    'paid',
    'charge',
    'charged',
    'charges',
    'cost',
    'costs',
    'fee',
    'fees',
    'price',
    'prices',
    'penalty',
    'billed',
    'covered',
    'covers',
  ],
  ['long', 'longer', 'overtime', 'extra', 'too'],
  ['ride', 'rides', 'riding', 'rider', 'riders', 'rent', 'rented', 'rentals', 'hire', 'keep', 'borrow'],
  ['hurt', 'injury', 'injuries', 'injured', 'accident', 'accidents'],
  ['age', 'aged', 'old', 'years', 'minimum', 'least'],
  ['return', 'returned', 'returns', 'returning', 'back', 'bring', 'bringing', 'brought'],
  ['lost', 'missing', 'stolen', 'never'],
  ['unlock', 'unlocks', 'release', 'releases'],
  ['error', 'errors', 'code', 'codes', 'fault', 'faults', 'wrong'],
  ['mean', 'means', 'meaning'],
  ['station', 'stations'],
  ['dock', 'docks', 'docked'],
  ['plan', 'plans', 'pass'],
]
const CLASS = new Map(SYNONYMS.flatMap((g) => g.map((w) => [w, g[0] ?? w] as const)))

/** Terms for the dense encoder: meaning classes, with every identifier or number as one class. */
export function denseTerms(ws: readonly string[]): string[] {
  return ws
    .filter((w) => !STOP.has(w) || CLASS.has(w))
    .map((w) => (/\d/.test(w) ? 'identifier' : (CLASS.get(w) ?? porterStem(w))))
}

/** One chunk: its article and the word offsets it covers. */
export interface Chunk {
  readonly doc: number
  readonly start: number
  readonly end: number
}

/**
 * Fixed-length chunks of a tokenised document with overlap: windows of `size` tokens starting every `size - overlap`
 * tokens, the last window ending at the document's end. Stands in for a missing engine function
 * (OMAI_ENGINE_GAPS.md, working-with-llms-1: `chunkTokens`).
 *
 * @param length - The number of tokens in the document.
 * @param size - Tokens per chunk (at least 1).
 * @param overlap - Tokens shared by neighbouring chunks (0 to size - 1).
 * @returns Half-open token ranges [start, end).
 */
export function chunkTokens(length: number, size: number, overlap: number): [number, number][] {
  const s = Math.max(1, Math.round(size))
  const stride = Math.max(1, s - Math.max(0, Math.min(s - 1, Math.round(overlap))))
  if (length <= s) return [[0, length]]
  const out: [number, number][] = []
  for (let start = 0; ; start += stride) {
    if (start + s >= length) {
      out.push([Math.max(0, length - s), length])
      break
    }
    out.push([start, start + s])
  }
  return out
}

/**
 * Reciprocal rank fusion (Cormack, Clarke and Büttcher 2009) of retrievers that return only some items: each item
 * scores the sum, over the lists that returned it (a finite score), of 1 / (k + rank), with ranks from 1. The engine's
 * `reciprocalRankFusion` gives the ranks; an item no list returned scores minus infinity.
 *
 * @param lists - Each retriever's score of every item, minus infinity for an item it did not return.
 * @param k - The damping constant (60 in the paper).
 * @returns The fused score of every item.
 */
export function fuseRetrieved(lists: readonly (readonly number[])[], k = 60): number[] {
  const terms = lists.map((scores) => toFlat(reciprocalRankFusion([scores as number[]], { k })))
  return (lists[0] ?? []).map((_, item) => {
    const returned = lists.flatMap((scores, j) => (Number.isFinite(scores[item]) ? [terms[j]?.[item] ?? 0] : []))
    return returned.length > 0 ? returned.reduce((a, b) => a + b, 0) : Number.NEGATIVE_INFINITY
  })
}

/** Item indices sorted by decreasing score (ties by index). */
export const rankingOf = (scores: readonly number[]): number[] =>
  scores.map((_, i) => i).sort((a, b) => (scores[b] ?? 0) - (scores[a] ?? 0) || a - b)

/** The ranking of the items a retriever returned: those with a finite score, best first. */
export const retrievedOf = (scores: readonly number[]): number[] =>
  rankingOf(scores).filter((i) => Number.isFinite(scores[i] ?? Number.NEGATIVE_INFINITY))

const ARTICLE_WORDS = ARTICLES.map((a) => words(a.text))

/** Where each question's answer sits in its article, as a word range [start, end). */
export const ANSWER_SPANS: readonly (readonly [number, number])[] = QUESTIONS.map((q) => {
  const doc = ARTICLE_WORDS[q.doc] ?? []
  const ans = words(q.answer)
  for (let i = 0; i + ans.length <= doc.length; i++)
    if (ans.every((w, j) => doc[i + j] === w)) return [i, i + ans.length] as const
  throw new Error(`answer of "${q.text}" not found in its article`)
})

/** The scores of one retriever for every question and chunk. */
export type ScoreTable = number[][]

/** One chunking of the corpus and every retriever's scores on it. */
export interface RetrievalRun {
  readonly chunks: readonly Chunk[]
  /** relevant[q][c] is 1 when chunk c holds the whole answer of question q. */
  readonly relevant: number[][]
  readonly bm25: ScoreTable
  readonly dense: ScoreTable
  readonly fused: ScoreTable
}

/** Dimensions of the latent semantic space of the toy dense encoder. */
export const DENSE_DIMENSIONS = 8

/** The toy dense encoder: fitted once on the twenty articles, then used to embed chunks and questions. */
export interface DenseEncoder {
  /** Unit vectors of length {@link DENSE_DIMENSIONS} for term lists from {@link denseTerms}. */
  embed(terms: readonly (readonly string[])[]): number[][]
}

function fitEncoder(): DenseEncoder {
  const split = (doc: string): string[] => doc.split(' ').filter((w) => w.length > 0)
  const { vectorizer, matrix } = tfidfVectorize(
    ARTICLE_WORDS.map((ws) => denseTerms(ws).join(' ')),
    { analyzer: split },
  )
  const space = lsa(toArray(toDense(matrix)) as number[][], DENSE_DIMENSIONS)
  return {
    embed(terms) {
      const x = toArray(
        toDense(
          tfidfTransform(
            vectorizer,
            terms.map((t) => t.join(' ')),
          ),
        ),
      ) as number[][]
      return x.map((row) => {
        // Fold into the latent space: x V_k, read from the term vectors V_k S_k.
        const v = space.singularValues.map(
          (s, j) => row.reduce((acc, w, t) => acc + w * (space.terms[t]?.[j] ?? 0), 0) / (s || 1),
        )
        const n = Math.hypot(...v) || 1
        return v.map((e) => e / n)
      })
    },
  }
}

/** The encoder, fitted on first use. */
let encoder: DenseEncoder | undefined
const ENCODER: DenseEncoder = {
  embed: (terms) => (encoder ??= fitEncoder()).embed(terms),
}

/**
 * Chunk the corpus and score every chunk for every question with BM25, the dense encoder and their fusion.
 *
 * @param size - Words per chunk.
 * @param overlap - Words shared by neighbouring chunks.
 * @param fusionK - The constant k of reciprocal rank fusion.
 * @returns The chunks, their relevance and the three score tables.
 */
export function runRetrieval(size: number, overlap: number, fusionK = 60): RetrievalRun {
  const chunks: Chunk[] = ARTICLE_WORDS.flatMap((ws, doc) =>
    chunkTokens(ws.length, size, overlap).map(([start, end]) => ({ doc, start, end })),
  )
  const chunkWords = chunks.map((c) => (ARTICLE_WORDS[c.doc] ?? []).slice(c.start, c.end))
  const relevant = QUESTIONS.map((q, i) => {
    const [a, b] = ANSWER_SPANS[i] ?? [0, 0]
    return chunks.map((c) => (c.doc === q.doc && c.start <= a && c.end >= b ? 1 : 0))
  })

  // A lexical retriever returns only the chunks that share a term with the query: the rest score minus infinity.
  const index = bm25(chunkWords.map(lexicalTerms))
  const bm = QUESTIONS.map((q) => {
    const terms = lexicalTerms(words(q.text))
    const scores = bm25Scores(index, terms)
    return scores.map((s, c) =>
      terms.some((t) => (index.termFrequencies[c]?.get(t) ?? 0) > 0) ? s : Number.NEGATIVE_INFINITY,
    )
  })

  const chunkVectors = ENCODER.embed(chunkWords.map(denseTerms))
  const dense = ENCODER.embed(QUESTIONS.map((q) => denseTerms(words(q.text)))).map((qu) =>
    chunkVectors.map((d) => d.reduce((acc, e, j) => acc + e * (qu[j] ?? 0), 0)),
  )

  const fused = QUESTIONS.map((_, i) => fuseRetrieved([bm[i] ?? [], dense[i] ?? []], fusionK))
  return { chunks, relevant, bm25: bm, dense, fused }
}

/**
 * The share of questions with a chunk holding the whole answer among the k best, by the engine's hit rate. A chunk the
 * retriever did not return (score minus infinity) never counts.
 */
export function recallAt(run: RetrievalRun, scores: ScoreTable, k: number, kinds?: readonly QuestionKind[]): number {
  const keep = QUESTIONS.map((q, i) => (kinds === undefined || kinds.includes(q.kind) ? i : -1)).filter((i) => i >= 0)
  if (keep.length === 0) return Number.NaN
  const finite = (s: number): number => (Number.isFinite(s) ? s : -1e9)
  return hitRate(
    keep.map((i) => (run.relevant[i] ?? []).map((r, c) => (Number.isFinite(scores[i]?.[c] ?? Number.NaN) ? r : 0))),
    keep.map((i) => (scores[i] ?? []).map(finite)),
    { k },
  ).estimate.value
}

/** The rank (from 1) of the best-ranked returned chunk that holds the answer of question q, or Infinity. */
export function answerRank(run: RetrievalRun, scores: ScoreTable, q: number): number {
  const order = retrievedOf(scores[q] ?? [])
  const r = order.findIndex((c) => (run.relevant[q]?.[c] ?? 0) > 0)
  return r < 0 ? Number.POSITIVE_INFINITY : r + 1
}
