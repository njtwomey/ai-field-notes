/**
 * Residual quantisation composed from engine calls (omai has k-means codebooks but no multi-stage quantiser): stage 1
 * is a k-means codebook of the points (`kmeansCodebook`, k-means++ seeding), stage d a k-means codebook of the
 * residuals the first d − 1 stages leave. A point is coded greedily, stage by stage, by its nearest codeword
 * (`nearestCentres`), and decoded as the sum of its first d codewords. Also the prefix tree of a set of codes.
 */
import { nearestCentres } from 'omai-engine/cluster'
import { kmeansCodebook } from 'omai-engine/numerics/spatial'
import { foldIn, type Key } from 'omai-engine/random'
import { toArray } from 'omai-engine/tensor'

type Rows = readonly (readonly number[])[]

/** A fitted residual quantiser: one codebook of K codewords per stage. */
export interface ResidualQuantiser {
  /** `codebooks[d]` is stage d's K × L codebook. */
  readonly codebooks: readonly number[][][]
  readonly levels: number
  readonly codewords: number
  /** Mean squared error of the training points after 1, …, D stages. */
  readonly distortionByLevel: readonly number[]
}

const minus = (a: Rows, b: Rows): number[][] => a.map((r, i) => r.map((v, j) => v - (b[i]?.[j] ?? 0)))
const meanSquare = (r: Rows) => r.reduce((s, row) => s + row.reduce((t, v) => t + v * v, 0), 0) / Math.max(1, r.length)

/**
 * Fit D stages of K codewords to the points, each stage by k-means on the residuals of the stages before.
 *
 * @param x - The points, n × L (n ≥ K).
 * @param options - Stages, codewords per stage, and the key of the k-means++ seeding (stage d uses `foldIn(key, d)`).
 * @returns The quantiser.
 */
export function residualQuantiser(
  x: Rows,
  options: { readonly levels: number; readonly codewords: number; readonly key: Key; readonly maxIterations?: number },
): ResidualQuantiser {
  const { levels, codewords, key } = options
  let residual: number[][] = x.map((r) => [...r])
  const codebooks: number[][][] = []
  const distortionByLevel: number[] = []
  for (let d = 0; d < levels; d++) {
    const book = toArray(
      kmeansCodebook(residual, codewords, {
        key: foldIn(key, d),
        ...(options.maxIterations === undefined ? {} : { maxIterations: options.maxIterations }),
      }).centroids,
    ) as number[][]
    codebooks.push(book)
    const labels = nearestCentres(residual, book).labels
    residual = minus(
      residual,
      labels.map((k) => book[k] ?? []),
    )
    distortionByLevel.push(meanSquare(residual))
  }
  return { codebooks, levels, codewords, distortionByLevel }
}

/**
 * The codes of points, greedily stage by stage: row i's digits are `codes[i * D + d]`.
 *
 * @param rq - The quantiser.
 * @param x - The points, n × L.
 * @returns The codes, n × D row-major.
 */
export function rqEncode(rq: ResidualQuantiser, x: Rows): Int32Array {
  const n = x.length
  const D = rq.levels
  const out = new Int32Array(n * D)
  let residual: number[][] = x.map((r) => [...r])
  for (let d = 0; d < D; d++) {
    const book = rq.codebooks[d] ?? []
    const labels = nearestCentres(residual, book).labels
    for (let i = 0; i < n; i++) out[i * D + d] = labels[i] ?? 0
    residual = minus(
      residual,
      labels.map((k) => book[k] ?? []),
    )
  }
  return out
}

/**
 * The reconstructions of codes from their first `levels` stages: the sums of the chosen codewords.
 *
 * @param rq - The quantiser.
 * @param codes - Codes, n × D row-major.
 * @param levels - How many leading stages to sum (default D).
 * @returns The reconstructions, n × L.
 */
export function rqDecode(rq: ResidualQuantiser, codes: ArrayLike<number>, levels = rq.levels): number[][] {
  const D = rq.levels
  const n = Math.floor(codes.length / D)
  const L = rq.codebooks[0]?.[0]?.length ?? 0
  return Array.from({ length: n }, (_, i) => {
    const out = new Array<number>(L).fill(0)
    for (let d = 0; d < levels; d++) {
      const row = rq.codebooks[d]?.[codes[i * D + d] ?? 0] ?? []
      for (let j = 0; j < L; j++) out[j] = (out[j] ?? 0) + (row[j] ?? 0)
    }
    return out
  })
}

/** One occupied code prefix: its digits, its depth, and the rows that share it, as a run of the rows ordered by code. */
export interface CodeNode {
  readonly prefix: readonly number[]
  readonly depth: number
  readonly count: number
  /** Where its rows start when the rows are sorted by code. */
  readonly offset: number
}

/**
 * The tree of occupied code prefixes, depths 1 to D: rows sorted by code (lexicographically), each prefix a run of them.
 *
 * @param codes - Codes, n × D row-major.
 * @param D - Digits per code.
 * @returns The nodes, by depth, then in code order.
 */
export function codePrefixTree(codes: ArrayLike<number>, D: number): CodeNode[] {
  const n = Math.floor(codes.length / D)
  const rows = Array.from({ length: n }, (_, i) => Array.from({ length: D }, (_, d) => codes[i * D + d] ?? 0))
  rows.sort((a, b) => {
    for (let d = 0; d < D; d++) if (a[d] !== b[d]) return (a[d] ?? 0) - (b[d] ?? 0)
    return 0
  })
  const nodes: CodeNode[] = []
  for (let depth = 1; depth <= D; depth++) {
    let start = 0
    for (let i = 1; i <= n; i++) {
      const same = i < n && rows[i]?.slice(0, depth).every((v, d) => v === rows[start]?.[d])
      if (!same) {
        nodes.push({ prefix: (rows[start] ?? []).slice(0, depth), depth, count: i - start, offset: start })
        start = i
      }
    }
  }
  return nodes
}
