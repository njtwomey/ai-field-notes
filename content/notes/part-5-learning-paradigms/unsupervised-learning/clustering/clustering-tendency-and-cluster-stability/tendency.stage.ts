/**
 * The tendency-and-stability study: three Gaussian blobs whose centres move apart, from one blob (separation 0) to
 * three well-separated ones. For each separation, the Hopkins statistic (`_shared/tendency`) and omai's k-means
 * stability index (Ben-Hur, Elisseeff and Guyon 2002) for k = 2 to 6.
 */
import { stabilityIndex } from 'omai-engine/cluster'
import { makeBlobs } from 'omai-engine/datasets'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item, toArray, toFlat } from 'omai-engine/tensor'
import { hopkins } from '../_shared/tendency'

/** Separations s on the grid of the study: the side of the centres' triangle, in blob standard deviations. */
export const SEPARATIONS = Array.from({ length: 17 }, (_, i) => i / 2)
/** The numbers of clusters the stability index tries. */
export const KS = [2, 3, 4, 5, 6]
/** Subsample pairs per k for the stability index. */
export const PAIRS = 20

/** Unit equilateral triangle: the blob centres at separation 1. */
const TRIANGLE = [
  [0, 0],
  [1, 0],
  [0.5, Math.sqrt(3) / 2],
]

/**
 * n points in three unit-variance Gaussian blobs (about n / 3 each) centred on an equilateral triangle of side s. The
 * same key at every s gives the same noise, so the points move apart continuously as s grows.
 */
export function separatedBlobs(n: number, s: number, seed: number): { x: number[][]; labels: number[] } {
  const counts = [0, 1, 2].map((j) => Math.floor(n / 3) + (j < n % 3 ? 1 : 0))
  const { data } = makeBlobs(keyFromPath(0, seed), {
    centers: TRIANGLE.map(([a, b]) => [a * s, b * s]),
    counts,
    sd: 1,
    shuffle: false,
  })
  return { x: toArray(data.x) as number[][], labels: Array.from(toFlat(data.y), Number) }
}

export type TendencyInput = { n: number; seed: number }

export type TendencyResult = {
  separations: number[]
  /** The Hopkins statistic at each separation (m = n / 10, mean of 10 draws). */
  hopkins: number[]
  /** Mean adjusted Rand index between clusterings of subsample pairs, per separation and k. */
  stability: number[][]
}

/** The Hopkins statistic and the stability index at every separation of the grid. */
export function sweep({ n, seed }: TendencyInput, progress: (f: number) => void = () => {}): TendencyResult {
  const hs: number[] = []
  const stability: number[][] = []
  for (const [i, s] of SEPARATIONS.entries()) {
    const { x } = separatedBlobs(n, s, seed)
    const g = new Generator(keyFromPath(0, seed, 1))
    hs.push(hopkins(x, Math.max(5, Math.round(n / 10)), 10, () => item(g.uniform([]))))
    stability.push(stabilityIndex(x, KS, keyFromPath(0, seed, 2), { pairs: PAIRS }).stability)
    progress((i + 1) / SEPARATIONS.length)
  }
  return { separations: SEPARATIONS, hopkins: hs, stability }
}
