/**
 * A synthetic zero-shot problem for `zero-shot-learning` (AttributeTransfer), composed from engine calls.
 *
 * Seven classes are described by three binary attributes (striped, hooved, aquatic). Five are seen in training; zebra
 * (striped, hooved) and clownfish (striped, aquatic) are not. An input x ∈ R^8 is M a + u_c + σ ε: a fixed mixing M of
 * the attribute vector a, a fixed class-specific offset u_c (what the attributes do not describe) and noise.
 *
 * Direct attribute prediction (Lampert et al.): one logistic regression per attribute on the seen classes (engine
 * `attributeClassifier` over `linearModel`, binomial), then each class scores Σ_k log p(a_k = a_ck | x). Generalised
 * zero-shot prediction takes the arg max over all seven classes after subtracting a calibration constant γ from the
 * seen classes' scores (engine `calibratedStacking`, Chao et al., 2016), scored by engine `generalisedZeroShot`.
 */
import { attributeClassifier, calibratedStacking, generalisedZeroShot } from 'omai-engine/learn'
import { linearModel } from 'omai-engine/linear'
import { Generator, keyFromPath } from 'omai-engine/random'
import { argmax, take, toArray, toFlat } from 'omai-engine/tensor'

export const ATTRIBUTES = ['striped', 'hooved', 'aquatic'] as const

export interface AnimalClass {
  readonly name: string
  readonly attributes: readonly [number, number, number]
  readonly seen: boolean
}

export const CLASSES: readonly AnimalClass[] = [
  { name: 'lion', attributes: [0, 0, 0], seen: true },
  { name: 'tiger', attributes: [1, 0, 0], seen: true },
  { name: 'horse', attributes: [0, 1, 0], seen: true },
  { name: 'seal', attributes: [0, 0, 1], seen: true },
  { name: 'water buffalo', attributes: [0, 1, 1], seen: true },
  { name: 'zebra', attributes: [1, 1, 0], seen: false },
  { name: 'clownfish', attributes: [1, 0, 1], seen: false },
]

const DIM = 8

/** Rows of every class: train rows of the seen classes, test rows of all classes. */
export interface AttributeData {
  readonly trainX: number[][]
  readonly trainClass: number[]
  readonly testX: number[][]
  readonly testClass: number[]
}

/** Draw the problem: `perClass` rows per class for training (seen only) and for testing (all), noise σ. */
export function attributeData(o: { perClass: number; noise: number; offset: number; seed: number }): AttributeData {
  const g = new Generator(keyFromPath(o.seed, 1))
  const mixing = toArray(g.normal([DIM, 3])) as number[][]
  const offsets = toArray(g.normal([CLASSES.length, DIM])) as number[][]
  const rows = (part: number, c: number) => {
    const eps = toArray(new Generator(keyFromPath(o.seed, 2, part, c)).normal([o.perClass, DIM])) as number[][]
    const a = CLASSES[c]?.attributes ?? [0, 0, 0]
    return eps.map((e) =>
      e.map(
        (v, j) =>
          1.5 * (mixing[j] ?? []).reduce((s, m, k) => s + m * (a[k] ?? 0), 0) +
          o.offset * (offsets[c]?.[j] ?? 0) +
          o.noise * v,
      ),
    )
  }
  const trainX: number[][] = []
  const trainClass: number[] = []
  const testX: number[][] = []
  const testClass: number[] = []
  CLASSES.forEach((cls, c) => {
    if (cls.seen)
      for (const r of rows(0, c)) {
        trainX.push(r)
        trainClass.push(c)
      }
    for (const r of rows(1, c)) {
      testX.push(r)
      testClass.push(c)
    }
  })
  return { trainX, trainClass, testX, testClass }
}

const SEEN = CLASSES.flatMap((cls, c) => (cls.seen ? [c] : []))
const UNSEEN = CLASSES.flatMap((cls, c) => (cls.seen ? [] : [c]))

/** Per test row, the log-score Σ_k log p(a_k = a_ck | x) of every class, from attribute classifiers fitted on the seen rows. */
export function attributeScores(data: AttributeData): number[][] {
  const fitted = attributeClassifier({
    attributes: CLASSES.map((c) => [...c.attributes]),
    estimator: linearModel({ family: 'binomial', alpha: 1e-2 }),
  }).fit({ x: data.trainX, y: data.trainClass })
  return toArray(fitted.scores(data.testX)) as number[][]
}

/** Mean per-class accuracy over seen and over unseen test rows, and their harmonic mean, at calibration γ. */
export function generalisedAccuracy(
  scores: number[][],
  testClass: number[],
  gamma: number,
  candidates: 'all' | 'unseen' = 'all',
): { seen: number; unseen: number; harmonic: number; perClass: number[] } {
  const calibrated = calibratedStacking(scores, SEEN, gamma)
  const predicted = candidates === 'all' ? argmax(calibrated, 1) : take(UNSEEN, argmax(take(calibrated, UNSEEN, 1), 1))
  const r = generalisedZeroShot(predicted, testClass, SEEN, CLASSES.length)
  const perClass = Array.from(toFlat(r.perClass)).map((v) => (Number.isNaN(v) ? 0 : v))
  return { seen: r.seen, unseen: r.unseen, harmonic: r.harmonic, perClass }
}
