import { toFlat } from 'omai-engine/tensor'
import type { Histogram } from 'omai-engine/stats'

/** A histogram as plain arrays for drawing: bar centres, counts and densities, and the edges. */
export type HistogramBars = { x: number[]; counts: number[]; density: number[]; edges: number[] }

/**
 * The bars of an omai-engine `stats` histogram (counted without `density`): one per bin, placed at the bin's centre,
 * with the density (count over n times the bin width) beside the count.
 */
export function histogramBars(h: Histogram): HistogramBars {
  const edges = toFlat(h.edges)
  const counts = toFlat(h.counts)
  const n = counts.reduce((a, b) => a + b, 0)
  return {
    x: edges.slice(0, -1).map((e, i) => (e + (edges[i + 1] ?? e)) / 2),
    counts,
    density: counts.map((c, i) => (n > 0 ? c / (n * ((edges[i + 1] ?? 0) - (edges[i] ?? 0) || 1)) : 0)),
    edges,
  }
}
