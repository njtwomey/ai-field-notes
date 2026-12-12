/**
 * A synthetic zero-shot problem for `zero-shot-learning` (AttributeTransfer), composed from engine calls; it stands in
 * for a missing engine attribute classifier (OMAI_ENGINE_GAPS.md, multi-task-and-meta-learning-1).
 *
 * Seven classes are described by three binary attributes (striped, hooved, aquatic). Five are seen in training; zebra
 * (striped, hooved) and clownfish (striped, aquatic) are not. An input x ∈ R^8 is M a + u_c + σ ε: a fixed mixing M of
 * the attribute vector a, a fixed class-specific offset u_c (what the attributes do not describe) and noise.
 *
 * Direct attribute prediction (Lampert et al.): one logistic regression per attribute on the seen classes (engine
 * `linearModel`, binomial), then each class scores Σ_k log p(a_k = a_ck | x). Generalised zero-shot prediction takes
 * the arg max over all seven classes after subtracting a calibration constant γ from the seen classes' scores
 * (calibrated stacking, Chao et al., 2016).
 */
import { linearModel } from 'omai-engine/linear'
import { Generator, keyFromPath } from 'omai-engine/random'
import { toArray } from 'omai-engine/tensor'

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

/** Per test row, the log-score Σ_k log p(a_k = a_ck | x) of every class, from attribute classifiers fitted on the seen rows. */
export function attributeScores(data: AttributeData): number[][] {
  const probs = ATTRIBUTES.map((_, k) => {
    const y = data.trainClass.map((c) => CLASSES[c]?.attributes[k] ?? 0)
    const fit = linearModel({ family: 'binomial', alpha: 1e-2 }).fit({ x: data.trainX, y })
    return Array.from(toArray(fit.predict(data.testX)) as number[]).map((p) => Math.min(1 - 1e-6, Math.max(1e-6, p)))
  })
  return data.testX.map((_, i) =>
    CLASSES.map((cls) =>
      cls.attributes.reduce((s, a, k) => {
        const p = probs[k]?.[i] ?? 0.5
        return s + Math.log(a === 1 ? p : 1 - p)
      }, 0),
    ),
  )
}

/** Mean per-class accuracy over seen and over unseen test rows, and their harmonic mean, at calibration γ. */
export function generalisedAccuracy(
  scores: number[][],
  testClass: number[],
  gamma: number,
  candidates: 'all' | 'unseen' = 'all',
): { seen: number; unseen: number; harmonic: number; perClass: number[] } {
  const correct = CLASSES.map(() => 0)
  const count = CLASSES.map(() => 0)
  scores.forEach((s, i) => {
    let best = -1
    let bestScore = -Infinity
    CLASSES.forEach((cls, c) => {
      if (candidates === 'unseen' && cls.seen) return
      const v = (s[c] ?? -Infinity) - (cls.seen ? gamma : 0)
      if (v > bestScore) {
        bestScore = v
        best = c
      }
    })
    const truth = testClass[i] ?? 0
    count[truth] = (count[truth] ?? 0) + 1
    if (best === truth) correct[truth] = (correct[truth] ?? 0) + 1
  })
  const perClass = correct.map((k, c) => k / Math.max(1, count[c] ?? 0))
  const avg = (seen: boolean) => {
    const cs = CLASSES.map((cls, c) => (cls.seen === seen ? c : -1)).filter((c) => c >= 0)
    return cs.reduce((s, c) => s + (perClass[c] ?? 0), 0) / cs.length
  }
  const seen = avg(true)
  const unseen = avg(false)
  return { seen, unseen, harmonic: seen + unseen > 0 ? (2 * seen * unseen) / (seen + unseen) : 0, perClass }
}
