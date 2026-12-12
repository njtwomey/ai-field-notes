/**
 * Matrix profile algorithms for the notes in time-series/similarity-search, sized for in-browser figures (n up to a
 * few thousand). Distances are z-normalised Euclidean: d² = 2m(1 − ρ), with ρ the Pearson correlation of the two
 * subsequences. Indices are 0-based.
 */
import { rollingMeanStd, slidingDotProduct as slidingDot } from 'omai-engine/signal'
import { allc, atsc, correctedArcCurve as cac, stump } from 'omai-engine/timeseries'

export type Stats = { mean: Float64Array; sd: Float64Array }

/**
 * Means and (population) standard deviations of every length-m subsequence, by omai's rolling statistics in O(n). The
 * deviation is floored at 1e-6 so a flat window does not divide by zero.
 */
export function movingStats(x: ArrayLike<number>, m: number): Stats {
  const { mean, std } = rollingMeanStd(Float64Array.from(x), m)
  return { mean: Float64Array.from(mean), sd: Float64Array.from(std, (s) => Math.max(s, 1e-6)) }
}

/** z-normalised distance from a dot product and the two subsequences' statistics. */
export const zDistance = (qt: number, m: number, mi: number, si: number, mj: number, sj: number) => {
  const rho = (qt - m * mi * mj) / (m * si * sj)
  return Math.sqrt(Math.max(2 * m * (1 - rho), 0))
}

/**
 * Sliding dot products of query q with every length-|q| subsequence of x, by FFT in O(n log n) (omai's sliding dot
 * product: the convolution of x with the reversed query, read off from index m − 1; direct for short inputs).
 */
export function slidingDotProduct(q: ArrayLike<number>, x: ArrayLike<number>): Float64Array {
  return slidingDot(Float64Array.from(q), Float64Array.from(x))
}

/** MASS: the distance profile of query q against every subsequence of x. */
export function mass(q: ArrayLike<number>, x: ArrayLike<number>, stats = movingStats(x, q.length)): Float64Array {
  const m = q.length
  const qt = slidingDotProduct(q, x)
  const { mean: qm, sd: qs } = movingStats(q, m)
  return qt.map((v, i) => zDistance(v, m, qm[0], qs[0], stats.mean[i], stats.sd[i]))
}

export type Profile = {
  /** P[i]: distance from subsequence i to its nearest non-trivial neighbour anywhere. */
  profile: Float64Array
  index: Int32Array
  /** Left profile: nearest neighbour among earlier subsequences only (j < i − e). */
  left: Float64Array
  leftIndex: Int32Array
  /** Right profile: nearest neighbour among later subsequences only (j > i + e). */
  right: Float64Array
  rightIndex: Int32Array
}

/** Default exclusion zone, ⌈m/4⌉: neighbours closer than this overlap too much to count as matches. */
export const exclusionZone = (m: number) => Math.ceil(m / 4)

/**
 * The exact self-join by omai's STUMP in O(n²) (diagonals of the distance matrix with the O(1) dot-product update
 * QT(i+1, j+1) = QT(i, j) − x[i] x[j] + x[i+m] x[j+m]), with the left and right profiles. The exclusion zone is
 * STUMPY's ⌈m/4⌉ (`exclusionZone`).
 */
export function selfJoin(x: ArrayLike<number>, m: number): Profile {
  // One batch of every diagonal: the profile in a single step, without the intermediate merges.
  const mp = stump(Float64Array.from(x), m, { batch: x.length })
  return {
    profile: Float64Array.from(mp.P),
    index: Int32Array.from(mp.I),
    left: Float64Array.from(mp.PL),
    leftIndex: Int32Array.from(mp.IL),
    right: Float64Array.from(mp.PR),
    rightIndex: Int32Array.from(mp.IR),
  }
}

/**
 * The full z-normalised distance matrix, n × n with the exclusion zone set to Infinity. For figures that replay an
 * anytime algorithm; O(n²) memory, so keep n small.
 */
export function distanceMatrix(x: ArrayLike<number>, m: number, e = exclusionZone(m)): Float64Array[] {
  const n = x.length - m + 1
  const { mean, sd } = movingStats(x, m)
  const D = Array.from({ length: n }, () => new Float64Array(n).fill(Infinity))
  for (let k = e + 1; k < n; k++) {
    let qt = 0
    for (let t = 0; t < m; t++) qt += x[t] * x[k + t]
    for (let i = 0; i + k < n; i++) {
      const j = i + k
      if (i > 0) qt += -x[i - 1] * x[j - 1] + x[i + m - 1] * x[j + m - 1]
      const d = zDistance(qt, m, mean[i], sd[i], mean[j], sd[j])
      D[i][j] = d
      D[j][i] = d
    }
  }
  return D
}

/**
 * STAMP replayed on a precomputed distance matrix: process rows in `order`, and after each row i update P[i] with its
 * row minimum and every P[j] with D[i][j] (the matrix is symmetric, so one row informs every column).
 */
export function anytimeProfile(D: Float64Array[], order: number[], rows: number): Float64Array {
  const n = D.length
  const p = new Float64Array(n).fill(Infinity)
  for (let r = 0; r < Math.min(rows, order.length); r++) {
    const i = order[r]
    const row = D[i]
    for (let j = 0; j < n; j++) {
      const d = row[j]
      if (d < p[i]) p[i] = d
      if (d < p[j]) p[j] = d
    }
  }
  return p
}

/** AB-join by omai's STUMP: for each subsequence of a, the distance to its nearest subsequence of b (no exclusion zone). */
export function abJoin(a: ArrayLike<number>, b: ArrayLike<number>, m: number) {
  const mp = stump(Float64Array.from(a), m, { tB: Float64Array.from(b), batch: a.length + b.length })
  return { profile: Float64Array.from(mp.P), index: Int32Array.from(mp.I) }
}

/**
 * FLUSS corrected arc curve, by omai's (STUMPY's _cac). Each subsequence i draws an arc to its nearest neighbour
 * index[i]; AC(i) counts arcs passing over position i. Under no structure the expected count is the parabola
 * IAC(i) = 2(i + 1)(n − 1 − i)/n, so CAC(i) = min(AC(i)/IAC(i), 1); values near 0 mark boundaries between regimes. The
 * first and last `edge` positions are set to 1 because arcs cannot cross there.
 */
export function correctedArcCurve(index: ArrayLike<number>, edge: number): Float64Array {
  return cac(index, edge, { exclusionFactor: 1 })
}

/**
 * The time-series chain anchored at `start`: follow right neighbours while each step is confirmed by the next
 * subsequence's left neighbour pointing back (the bidirectional condition of Zhu et al.), by omai's atsc.
 */
export function chainFrom(start: number, rightIndex: ArrayLike<number>, leftIndex: ArrayLike<number>): number[] {
  return atsc(leftIndex, rightIndex, start)
}

/** The longest chain over all anchors (the unanchored chain), by omai's allc. */
export function longestChain(rightIndex: ArrayLike<number>, leftIndex: ArrayLike<number>): number[] {
  return allc(leftIndex, rightIndex).longest
}
