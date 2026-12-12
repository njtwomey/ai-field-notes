/**
 * Figure code for k-modes and k-prototypes (Huang 1998): records with categorical attributes (integer codes) and,
 * optionally, numeric ones, clustered by a Lloyd-style loop whose prototypes hold the mean of each numeric attribute and
 * the mode of each categorical one. The dissimilarity of a record to a prototype is the squared Euclidean distance over
 * the numeric attributes plus gamma times the number of mismatched categorical attributes (k-modes is the case with no
 * numeric attributes). `kPrototypesTrace` and `kPrototypesFit` stand in for a missing omai-engine estimator
 * (`kPrototypes`, sketched in OMAI_ENGINE_GAPS.md under clustering-3); they are composed from omai's `mode` (ties to
 * the smallest code), `squaredDistancesToCentres`, the `hamming` distance, `makeBlobs`, `categorical` and
 * `adjustedRandScore`.
 */
import { squaredDistancesToCentres } from 'omai-engine/cluster'
import { makeBlobs } from 'omai-engine/datasets'
import { pairwiseDistances } from 'omai-engine/distances'
import { adjustedRandScore } from 'omai-engine/metrics'
import { categorical, choice, keyFromPath } from 'omai-engine/random'
import { mode } from 'omai-engine/stats'
import { toArray, toFlat } from 'omai-engine/tensor'

/** A table: numeric attributes `[n, p]` (p may be 0) and categorical attributes as integer codes `[n, q]`. */
export interface MixedRows {
  readonly numeric: number[][]
  readonly categorical: number[][]
}

/** A prototype: the mean of each numeric attribute and the mode of each categorical one. */
export interface Prototype {
  readonly numeric: number[]
  readonly categorical: number[]
}

/** One half-step of the loop: the prototypes, the labels, every record's dissimilarity to every prototype, the cost. */
export interface PrototypeState {
  readonly phase: 'assign' | 'update'
  readonly prototypes: Prototype[]
  readonly labels: number[]
  /** Dissimilarities `[n][k]` to the prototypes of this state. */
  readonly dissimilarities: number[][]
  /** The sum of each record's dissimilarity to its own prototype. */
  readonly cost: number
}

/** Dissimilarities `[n][k]`: squared distances over the numeric attributes plus gamma times the mismatch counts. */
export function dissimilarities(rows: MixedRows, prototypes: Prototype[], gamma: number): number[][] {
  const n = rows.categorical.length
  const k = prototypes.length
  const q = rows.categorical[0]?.length ?? 0
  const p = rows.numeric[0]?.length ?? 0
  const num =
    p > 0
      ? squaredDistancesToCentres(
          rows.numeric,
          prototypes.map((m) => m.numeric),
        )
      : []
  // omai's hamming distance is the fraction of attributes that differ; times q it is the count of mismatches.
  const mismatch =
    q > 0
      ? Array.from(
          toFlat(
            pairwiseDistances(
              rows.categorical,
              prototypes.map((m) => m.categorical),
              'hamming',
            ),
          ),
        )
      : []
  return Array.from({ length: n }, (_, i) =>
    Array.from(
      { length: k },
      (_, j) => (p > 0 ? (num[i * k + j] ?? 0) : 0) + (q > 0 ? gamma * Math.round(q * (mismatch[i * k + j] ?? 0)) : 0),
    ),
  )
}

/** The nearest prototype of every record (ties to the lower-numbered prototype) and the cost. */
function assign(d: number[][]): { labels: number[]; cost: number } {
  let cost = 0
  const labels = d.map((row) => {
    let best = 0
    for (let j = 1; j < row.length; j++) if (row[j] < row[best]) best = j
    cost += row[best]
    return best
  })
  return { labels, cost }
}

/** New prototypes from the labels: numeric means and categorical modes (an empty cluster keeps its prototype). */
function update(rows: MixedRows, labels: number[], old: Prototype[]): Prototype[] {
  const p = rows.numeric[0]?.length ?? 0
  const q = rows.categorical[0]?.length ?? 0
  return old.map((m, j) => {
    const idx = labels.flatMap((l, i) => (l === j ? [i] : []))
    if (idx.length === 0) return m
    return {
      numeric: Array.from({ length: p }, (_, a) => idx.reduce((s, i) => s + rows.numeric[i][a], 0) / idx.length),
      categorical: Array.from({ length: q }, (_, a) => mode(idx.map((i) => rows.categorical[i][a])).mode),
    }
  })
}

const rowAsPrototype = (rows: MixedRows, i: number): Prototype => ({
  numeric: [...(rows.numeric[i] ?? [])],
  categorical: [...rows.categorical[i]],
})

/**
 * Every half-step of k-prototypes from the given starting records: an assignment to the starting prototypes, then
 * alternating updates and assignments until an assignment changes no label (at most `maxRounds` rounds).
 */
export function kPrototypesTrace(
  rows: MixedRows,
  start: readonly number[],
  gamma: number,
  maxRounds = 20,
): PrototypeState[] {
  let prototypes = start.map((i) => rowAsPrototype(rows, i))
  let d = dissimilarities(rows, prototypes, gamma)
  let { labels, cost } = assign(d)
  const states: PrototypeState[] = [{ phase: 'assign', prototypes, labels, dissimilarities: d, cost }]
  for (let r = 0; r < maxRounds; r++) {
    prototypes = update(rows, labels, prototypes)
    d = dissimilarities(rows, prototypes, gamma)
    cost = labels.reduce((s, l, i) => s + d[i][l], 0)
    states.push({ phase: 'update', prototypes, labels, dissimilarities: d, cost })
    const next = assign(d)
    const changed = next.labels.some((l, i) => l !== labels[i])
    labels = next.labels
    states.push({ phase: 'assign', prototypes, labels, dissimilarities: d, cost: next.cost })
    if (!changed) break
  }
  return states
}

/** The lowest-cost k-prototypes run over `restarts` random choices of k starting records. */
export function kPrototypesFit(
  rows: MixedRows,
  k: number,
  gamma: number,
  restarts: number,
  seed: number,
): { labels: number[]; cost: number } {
  const n = rows.categorical.length
  let best: { labels: number[]; cost: number } | undefined
  for (let r = 0; r < restarts; r++) {
    const start = Array.from(toFlat(choice(keyFromPath(seed, r), n, k, { replace: false })), Number)
    const states = kPrototypesTrace(rows, start, gamma)
    const last = states[states.length - 1]
    if (!best || last.cost < best.cost) best = { labels: last.labels, cost: last.cost }
  }
  return best ?? { labels: [], cost: 0 }
}

/** The attributes of the worked example: names, and the levels of each categorical attribute in code order. */
export const WORKED_ATTRIBUTES = ['colour', 'shape', 'size'] as const
export const WORKED_LEVELS = [
  ['red', 'blue', 'green'],
  ['circle', 'square', 'triangle'],
  ['small', 'medium', 'large'],
] as const
export const WORKED_NAMES = ['A', 'B', 'C', 'D', 'E', 'F']

/** The six records of the worked example, with a price as the numeric attribute. */
export const WORKED: MixedRows = {
  categorical: [
    [0, 0, 0], // A red circle small
    [0, 0, 1], // B red circle medium
    [0, 1, 0], // C red square small
    [1, 1, 2], // D blue square large
    [1, 2, 2], // E blue triangle large
    [1, 1, 1], // F blue square medium
  ],
  numeric: [[2], [3], [2.5], [9], [8], [4]],
}

/** The worked records without the price: the k-modes table. */
export const WORKED_CATEGORICAL: MixedRows = { categorical: WORKED.categorical, numeric: [] }

/** A record or prototype written out: `red circle small`, with the price when there is one. */
export function describe(categoricalCodes: readonly number[], numeric: readonly number[] = []): string {
  const words = categoricalCodes.map((c, a) => WORKED_LEVELS[a][c]).join(' ')
  return numeric.length ? `${words}, ${numeric.map((v) => v.toFixed(2)).join(', ')}` : words
}

/**
 * A mixed table of 2 n rows with two structures that disagree. The numeric attributes (x₁, x₂) come from two unit
 * Gaussian blobs centred at (−1.5, 0) and (1.5, 0); the two categorical attributes (three levels each) come from a second,
 * independent grouping: group 0 draws levels with probabilities (0.75, 0.2, 0.05), group 1 with (0.05, 0.2, 0.75).
 */
export function mixedTable(
  perGroup: number,
  seed: number,
): {
  rows: MixedRows
  numericTruth: number[]
  categoricalTruth: number[]
} {
  const n = 2 * perGroup
  const { data } = makeBlobs(keyFromPath(seed, 1), {
    centers: [
      [-1.5, 0],
      [1.5, 0],
    ],
    counts: [perGroup, perGroup],
    sd: 1,
  })
  const numeric = toArray(data.x) as number[][]
  const numericTruth = Array.from(toFlat(data.y), Number)
  const categoricalTruth = Array.from(toFlat(categorical(keyFromPath(seed, 2), [0.5, 0.5], [n])), Number)
  const levels = [0, 1].map((g) =>
    [0, 1].map((a) =>
      Array.from(
        toFlat(categorical(keyFromPath(seed, 3 + a, g), g === 0 ? [0.75, 0.2, 0.05] : [0.05, 0.2, 0.75], [n])),
        Number,
      ),
    ),
  )
  const cats = categoricalTruth.map((g, i) => [levels[g][0][i], levels[g][1][i]])
  return { rows: { numeric, categorical: cats }, numericTruth, categoricalTruth }
}

/** Agreement (adjusted Rand index) of a clustering with each of the two structures of `mixedTable`. */
export function agreement(labels: number[], numericTruth: number[], categoricalTruth: number[]) {
  return {
    numeric: adjustedRandScore(numericTruth, labels).estimate.value,
    categorical: adjustedRandScore(categoricalTruth, labels).estimate.value,
  }
}

/** The agreement of the best k = 2 fit with each structure at every gamma of a grid. */
export function gammaSweep(
  table: ReturnType<typeof mixedTable>,
  gammas: readonly number[],
  restarts: number,
  seed: number,
): { numeric: number[]; categorical: number[] } {
  const numeric: number[] = []
  const cat: number[] = []
  for (const g of gammas) {
    const fit = kPrototypesFit(table.rows, 2, g, restarts, seed)
    const a = agreement(fit.labels, table.numericTruth, table.categoricalTruth)
    numeric.push(a.numeric)
    cat.push(a.categorical)
  }
  return { numeric, categorical: cat }
}
