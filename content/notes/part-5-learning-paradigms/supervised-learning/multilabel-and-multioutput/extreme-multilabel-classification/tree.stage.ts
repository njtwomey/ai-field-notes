/**
 * A label tree against exhaustive scoring for extreme multilabel classification, in the stage worker. Labels are unit
 * vectors in 32 dimensions grouped in topics of 16; a query is the normalised sum of three labels of one topic plus
 * noise, and those three labels are its true labels. Every method scores a label by the inner product of its vector
 * with the query. The exhaustive method scores all `L` labels; the label tree (omai's `labelTree`, balanced 2-means)
 * scores only the labels in the leaves omai's `beamSearch` reaches. Precision at k is omai's `precisionAtK`.
 */
import { precisionAtK } from 'omai-engine/metrics'
import { beamSearch, labelTree } from 'omai-engine/numerics/spatial'
import { Generator, keyFromPath } from 'omai-engine/random'
import { toFlat } from 'omai-engine/tensor'
import { exhaustiveTop, unitMean } from '../_shared/label-tree'

export interface TreeInput {
  /** Number of labels. */
  readonly labels: number
  /** Most labels in a leaf. */
  readonly leafSize: number
  /** Standard deviation of the noise added to each coordinate of a query. */
  readonly noise: number
  readonly seed: number
}

export interface BeamPoint {
  readonly beam: number
  /** Precision at 1 and at 3 against the true labels. */
  readonly p1: number
  readonly p3: number
  /** Mean number of node and label scores per query. */
  readonly scored: number
  /** Share of the exhaustive top 3 that the beam search also returns. */
  readonly agreement: number
}

export interface TreeResult {
  readonly input: TreeInput
  readonly nodes: number
  readonly depth: number
  readonly leaves: number
  readonly exhaustive: { readonly p1: number; readonly p3: number }
  readonly beams: BeamPoint[]
}

export const DIM = 32
export const TOPIC_SIZE = 16
export const QUERIES = 300
export const BEAMS = [1, 2, 4, 8, 16, 32, 64]
const LABEL_NOISE = 0.12

const vectors = (g: Generator, rows: number) => {
  const z = Array.from(toFlat(g.normal([rows, DIM])), Number)
  return Array.from({ length: rows }, (_, i) => z.slice(DIM * i, DIM * i + DIM))
}

/** Draw labels and queries, build the tree and run every beam width. */
export function treeStudy(input: TreeInput, progress: (fraction: number) => void): TreeResult {
  const { labels, leafSize, noise, seed } = input
  const topics = Math.max(1, Math.round(labels / TOPIC_SIZE))
  const g = new Generator(keyFromPath(seed, 1))
  const protos = vectors(g, topics).map((v) => unitMean([v]))
  const labelVectors = vectors(g, labels).map((e, l) =>
    unitMean([protos[l % topics].map((p, i) => p + LABEL_NOISE * e[i])]),
  )
  const q = new Generator(keyFromPath(seed, 2))
  const picks = Array.from(toFlat(q.integers(0, TOPIC_SIZE * 1000, [QUERIES, 4])), Number)
  const qNoise = vectors(q, QUERIES)
  const queries: { x: number[]; truth: number[] }[] = []
  for (let i = 0; i < QUERIES; i++) {
    const topic = picks[4 * i] % topics
    const members = Array.from({ length: Math.ceil((labels - topic) / topics) }, (_, m) => topic + m * topics)
    const truth: number[] = []
    for (let j = 1; truth.length < Math.min(3, members.length); j++) {
      const l = members[(picks[4 * i + Math.min(j, 3)] + j) % members.length]
      if (!truth.includes(l)) truth.push(l)
    }
    const sum = labelVectors[truth[0]].map((_, d) => truth.reduce((a, l) => a + labelVectors[l][d], 0))
    queries.push({ x: unitMean([sum.map((v, d) => v + noise * qNoise[i][d])]), truth })
  }
  const tree = labelTree(labelVectors, { leafSize, key: keyFromPath(seed, 3) })
  const nodes = tree.nodes
  progress(0.3)
  // Relevance rows for omai's precisionAtK, and a score matrix that puts a ranked top 3 first.
  const relevance = queries.map((qq) => {
    const row = new Array<number>(labels).fill(0)
    for (const l of qq.truth) row[l] = 1
    return row
  })
  const ranked = (tops: number[][]) =>
    tops.map((top) => {
      const row = new Array<number>(labels).fill(0)
      top.forEach((l, r) => (row[l] = top.length - r))
      return row
    })
  const precision = (tops: number[][], k: number) => precisionAtK(relevance, ranked(tops), { k }).estimate.value
  const exact = queries.map((qq) => exhaustiveTop(labelVectors, qq.x, 3))
  const beams: BeamPoint[] = BEAMS.map((beam, b) => {
    let scored = 0
    let agreement = 0
    const tops = queries.map((qq, i) => {
      const r = beamSearch(tree, qq.x, { beam, k: 3 })
      scored += r.scored
      agreement += r.top.filter((l) => exact[i].includes(l)).length / 3
      return r.top
    })
    progress(0.3 + (0.7 * (b + 1)) / BEAMS.length)
    return {
      beam,
      p1: precision(tops, 1),
      p3: precision(tops, 3),
      scored: scored / QUERIES,
      agreement: agreement / QUERIES,
    }
  })
  return {
    input,
    nodes: nodes.length,
    depth: Math.max(...nodes.map((n) => n.depth)),
    leaves: nodes.filter((n) => n.children === null).length,
    exhaustive: { p1: precision(exact, 1), p3: precision(exact, 3) },
    beams,
  }
}
