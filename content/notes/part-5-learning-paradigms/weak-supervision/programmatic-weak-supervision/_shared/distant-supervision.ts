/**
 * A toy knowledge base aligned with a toy corpus, for the distant supervision note. One relation, "born in". Every
 * sentence that mentions a (person, city) pair is a point in a two-dimensional stand-in for a sentence encoder's space:
 * sentences that express the relation sit around one centre, sentences that only mention the pair around another.
 * Distant supervision labels every sentence of a pair with the pair's label in the knowledge base; the truth is whether
 * the sentence expresses the relation. Two learners are trained on the distant labels with engine calls: a
 * sentence-level logistic regression (`linearModel`), and a bag-level multiple-instance learner over the sentences of
 * each pair (`multipleInstanceSvm` with the same logistic base).
 */
import { bagData, multipleInstanceSvm } from 'omai-engine/learn'
import { linearModel } from 'omai-engine/linear'
import { Generator, keyFromPath } from 'omai-engine/random'
import { toFlat } from 'omai-engine/tensor'

/** The centre of the sentences that express the relation, of those that only mention the pair, and their spread. */
export const EXPRESSING: readonly [number, number] = [1.6, 1.2]
export const MENTIONING: readonly [number, number] = [0, 0]
const SPREAD = 0.8

export type BagMode = 'instance' | 'bag'

export interface CorpusOptions {
  /** Entity pairs that hold the relation. */
  readonly related: number
  /** Entity pairs that do not. */
  readonly unrelated: number
  /** Sentences that mention each pair. */
  readonly sentences: number
  /** The chance that a sentence mentioning a related pair expresses the relation. */
  readonly expression: number
  /** The share of related pairs whose fact is missing from the knowledge base. */
  readonly missing: number
  readonly seed: number
}

export interface Corpus {
  /** Sentence features `[n][2]`. */
  readonly x: number[][]
  /** 1 when the sentence expresses the relation. */
  readonly truth: number[]
  /** The distant label: 1 when the knowledge base links the sentence's pair by the relation. */
  readonly distant: number[]
  /** The pair (bag) of each sentence. */
  readonly pair: number[]
}

/** Draws a corpus, related pairs first, each pair with its bag of sentences; `split` 1 is a fresh corpus for testing. */
export function alignedCorpus(o: CorpusOptions, split = 0): Corpus {
  const g = new Generator(keyFromPath(o.seed, 11, split))
  const pairs = o.related + o.unrelated
  const dropped = toFlat(g.uniform([pairs]))
  const n = pairs * o.sentences
  const u = toFlat(g.uniform([n]))
  const z = toFlat(g.normal([n, 2]))
  const x: number[][] = []
  const truth: number[] = []
  const distant: number[] = []
  const pair: number[] = []
  for (let p = 0; p < pairs; p++) {
    const related = p < o.related
    const kb = related && dropped[p] >= o.missing ? 1 : 0
    for (let s = 0; s < o.sentences; s++) {
      const i = p * o.sentences + s
      const expresses = related && u[i] < o.expression ? 1 : 0
      const c = expresses ? EXPRESSING : MENTIONING
      x.push([c[0] + SPREAD * z[2 * i], c[1] + SPREAD * z[2 * i + 1]])
      truth.push(expresses)
      distant.push(kb)
      pair.push(p)
    }
  }
  return { x, truth, distant, pair }
}

/** Precision, recall and accuracy of 0/1 labels against the truth (precision NaN when nothing is labelled 1). */
export function labelQuality(labels: readonly number[], truth: readonly number[]) {
  let tp = 0
  let fp = 0
  let fn = 0
  let right = 0
  labels.forEach((l, i) => {
    if (l === 1 && truth[i] === 1) tp++
    else if (l === 1) fp++
    else if (truth[i] === 1) fn++
    if (l === truth[i]) right++
  })
  return {
    precision: tp + fp > 0 ? tp / (tp + fp) : Number.NaN,
    recall: tp + fn > 0 ? tp / (tp + fn) : Number.NaN,
    accuracy: labels.length > 0 ? right / labels.length : Number.NaN,
  }
}

type Decision = (x: number[][]) => Float64Array | number[]

/** The segment of the line `decision = 0` of a linear decision function inside the box `[-3, 4.5]²` (empty if none). */
function boundary(decision: Decision): { x: number[]; y: number[] } {
  const [b, f1, f2] = Array.from(
    decision([
      [0, 0],
      [1, 0],
      [0, 1],
    ]),
  )
  const w1 = f1 - b
  const w2 = f2 - b
  const lo = -3
  const hi = 4.5
  const pts: [number, number][] = []
  if (Math.abs(w2) > 1e-12)
    for (const x1 of [lo, hi]) {
      const x2 = -(b + w1 * x1) / w2
      if (x2 >= lo && x2 <= hi) pts.push([x1, x2])
    }
  if (Math.abs(w1) > 1e-12)
    for (const x2 of [lo, hi]) {
      const x1 = -(b + w2 * x2) / w1
      if (x1 > lo && x1 < hi) pts.push([x1, x2])
    }
  return pts.length >= 2 ? { x: [pts[0][0], pts[1][0]], y: [pts[0][1], pts[1][1]] } : { x: [], y: [] }
}

const toLabels = (scores: ArrayLike<number>) => Array.from(scores, (s) => (s > 0 ? 1 : 0))

/**
 * The study of the figure. The sentence-level learner fits logistic regression to the distant labels as if they were
 * clean. The bag-level learner is mi-SVM (`instance`: every sentence of a positive pair starts positive and is relabelled
 * by the margin, at least one per pair staying positive) or MI-SVM (`bag`: one witness sentence per positive pair) over
 * the same logistic base. Each learner relabels its own training sentences; the readouts compare those labels with the
 * truth, and each learner's accuracy on a fresh corpus from the same world.
 */
export function distantSupervisionStudy(o: CorpusOptions, mode: BagMode) {
  const train = alignedCorpus(o, 0)
  const test = alignedCorpus({ ...o, missing: 0 }, 1)
  const logistic = () => linearModel({ family: 'binomial', alpha: 1e-3 })
  const sentence = logistic().fit({ x: train.x, y: train.distant })
  const bag = multipleInstanceSvm(logistic(), { mode, maxIter: 30 }).fit(
    bagData(train.x, train.pair, { y: train.distant }),
  )
  const sentenceScore: Decision = (x) => toFlat(sentence.decisionFunction(x))
  const bagScore: Decision = (x) => toFlat(bag.decisionFunction(x))
  const labels = {
    distant: train.distant,
    sentence: toLabels(sentenceScore(train.x)),
    bag: toLabels(bagScore(train.x)),
  }
  return {
    train,
    labels,
    quality: {
      distant: labelQuality(labels.distant, train.truth),
      sentence: labelQuality(labels.sentence, train.truth),
      bag: labelQuality(labels.bag, train.truth),
    },
    test: {
      sentence: labelQuality(toLabels(sentenceScore(test.x)), test.truth).accuracy,
      bag: labelQuality(toLabels(bagScore(test.x)), test.truth).accuracy,
    },
    boundaries: { sentence: boundary(sentenceScore), bag: boundary(bagScore) },
  }
}
