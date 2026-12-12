/**
 * Density histograms for the histogram figure, from the engine's binning: equal-width bins from a chosen origin,
 * equal-count bins with edges at sample quantiles, and the least-squares cross-validation score of a bin width.
 */
import { histogram as binCounts, histogramBinEdges } from 'omai-engine/stats'
import { toFlat } from 'omai-engine/tensor'

/** A density histogram: bin edges, centres, heights ν_k/(n h_k), and the height at any x. */
export interface DensityHistogram {
  readonly edges: number[]
  readonly centres: number[]
  readonly heights: number[]
  at(x: number): number
}

function fromEdges(data: readonly number[], edges: number[]): DensityHistogram {
  const counts = Array.from(toFlat(binCounts([...data], { bins: edges }).counts))
  const heights = counts.map((c, k) => c / (data.length * (edges[k + 1] - edges[k])))
  const centres = counts.map((_, k) => (edges[k] + edges[k + 1]) / 2)
  const at = (x: number) => {
    if (x < edges[0] || x > edges[edges.length - 1]) return 0
    let lo = 0
    let hi = edges.length - 1
    while (hi - lo > 1) {
      const mid = (lo + hi) >> 1
      if (edges[mid] <= x) lo = mid
      else hi = mid
    }
    return heights[lo]
  }
  return { edges, centres, heights, at }
}

/** Equal-width bins [origin + kh, origin + (k + 1)h) covering `domain`. */
export function equalWidthHistogram(
  data: readonly number[],
  h: number,
  origin: number,
  domain: readonly [number, number],
): DensityHistogram {
  const first = origin + Math.floor((domain[0] - origin) / h) * h
  const bins = Math.ceil((domain[1] - first) / h)
  return fromEdges(
    data,
    Array.from({ length: bins + 1 }, (_, k) => first + k * h),
  )
}

/**
 * Equal-count bins: as many bins as equal-width bins of width h would put over the data's range, with edges at the
 * sample quantiles k/m (engine `histogramBinEdges` with `{ quantiles: m }`), so each bin holds about n/m points.
 */
export function equalCountHistogram(data: readonly number[], h: number): DensityHistogram {
  const m = Math.max(1, Math.ceil((Math.max(...data) - Math.min(...data)) / h))
  return fromEdges(data, Array.from(toFlat(histogramBinEdges([...data], { bins: { quantiles: m } }))))
}

/**
 * The least-squares cross-validation score of an equal-width histogram with bins anchored at `origin` (the engine's
 * `bins: 'cv'` chooses a bin count over the data's range, with the first edge at the minimum, and returns no score),
 * 2/((n − 1)h) − (n + 1)/((n − 1)h) Σ p̂ₖ², with p̂ₖ the share of the sample in bin k. Lower is better.
 */
export function histogramCv(data: readonly number[], h: number, origin: number): number {
  const n = data.length
  const lo = Math.min(...data)
  const first = origin + Math.floor((lo - origin) / h) * h
  const bins = Math.ceil((Math.max(...data) - first) / h) + 1
  const edges = Array.from({ length: bins + 1 }, (_, k) => first + k * h)
  const counts = toFlat(binCounts([...data], { bins: edges }).counts)
  const sumSquares = Array.from(counts).reduce((s, c) => s + (c / n) ** 2, 0)
  return 2 / ((n - 1) * h) - ((n + 1) / ((n - 1) * h)) * sumSquares
}
