/**
 * Histogram split search for the figures of this category: one feature binned by omai's `binFeatures` (scikit-learn's
 * bin mapper), per-bin sums of gradients and Hessians, and the second-order gain at each bin edge, beside the exact
 * scan over every midpoint. The boosting runs themselves are omai's `histGradientBoostingRegressor`.
 */
import { generate } from 'omai-engine/data'
import { friedman1 } from 'omai-engine/datasets'
import { binFeatures, histGradientBoostingRegressor } from 'omai-engine/ensembles'
import { matrixView } from 'omai-engine/learn'
import { keyFromPath } from 'omai-engine/random'
import { toFlat } from 'omai-engine/tensor'
import { newtonGain, newtonSplitScan } from './second-order'

/** Friedman's first problem (10 uniform features, 5 relevant, noise sd 1) as plain rows. */
export function friedmanRows(n: number, seed: number, part: number): { x: number[][]; y: number[] } {
  const data = generate(friedman1, { knobs: { n, noise: 1 }, key: keyFromPath(seed, part) }).data
  const d = data.x.shape[1] ?? 10
  const flat = toFlat(data.x)
  return { x: Array.from({ length: n }, (_, i) => flat.slice(i * d, (i + 1) * d)), y: toFlat(data.y) }
}

/** The gradient and Hessian histograms of one feature: per bin, the count of rows and the sums of g and h. */
export type GradientHistogram = { edges: number[]; count: number[]; G: number[]; H: number[] }

/**
 * Stand-in for a missing engine function (`gradientHistogram`, see OMAI_ENGINE_GAPS.md): bin one feature with omai's
 * `binFeatures` and accumulate each row's gradient and Hessian into its bin, one pass over the rows.
 */
export function gradientHistogram(
  x: readonly number[],
  g: readonly number[],
  h: readonly number[],
  maxBins: number,
): GradientHistogram {
  const binning = binFeatures(
    matrixView(
      x.map((v) => [v]),
      'gradientHistogram',
    ),
    maxBins,
  )
  const edges = [...(binning.edges[0] ?? [])]
  const bins = edges.length + 1
  const count = new Array<number>(bins).fill(0)
  const G = new Array<number>(bins).fill(0)
  const H = new Array<number>(bins).fill(0)
  binning.codes.forEach((b, i) => {
    count[b] += 1
    G[b] += g[i]
    H[b] += h[i]
  })
  return { edges, count, G, H }
}

/** The second-order gain at every bin edge of a histogram: a scan over bins instead of rows. */
export function histogramSplitScan(hist: GradientHistogram, lambda: number): { thresholds: number[]; gains: number[] } {
  const Gt = hist.G.reduce((a, v) => a + v, 0)
  const Ht = hist.H.reduce((a, v) => a + v, 0)
  let GL = 0
  let HL = 0
  const gains = hist.edges.map((_, b) => {
    GL += hist.G[b]
    HL += hist.H[b]
    return newtonGain({ GL, HL, GR: Gt - GL, HR: Ht - HL }, lambda)
  })
  return { thresholds: hist.edges, gains }
}

/** Gradients and Hessians of the squared loss at the starting prediction, the mean of y: g = mean - y, h = 1. */
export function squaredLossAtMean(y: readonly number[]): { g: number[]; h: number[] } {
  const mean = y.reduce((a, v) => a + v, 0) / y.length
  return { g: y.map((v) => mean - v), h: y.map(() => 1) }
}

/** The exact scan of one feature (every midpoint), for comparison. */
export const exactSplitScan = newtonSplitScan

export const BIN_LADDER = [2, 4, 8, 16, 32, 64, 128, 255]

export type BinsInput = { iterations: number; seed: number }
export type BinsResult = { bins: number[]; validMse: number[]; usedBins: number[] }

/**
 * Validation error against the number of bins: omai's histogram gradient boosting (squared loss, 31 leaves, at least 20
 * rows per leaf, learning rate 0.1) on 600 training rows of Friedman's problem, scored on 2000 fresh rows.
 */
export function validationAgainstBins(input: BinsInput, progress: (f: number) => void = () => {}): BinsResult {
  const train = friedmanRows(600, input.seed, 1)
  const valid = friedmanRows(2000, input.seed, 2)
  const validMse: number[] = []
  const usedBins: number[] = []
  BIN_LADDER.forEach((b, k) => {
    const model = histGradientBoostingRegressor({ nEstimators: input.iterations, maxBins: b }).fit(train, {
      key: keyFromPath(input.seed, 3, k),
    })
    const pred = toFlat(model.predict(valid.x))
    validMse.push(pred.reduce((a, p, i) => a + (p - valid.y[i]) ** 2, 0) / pred.length)
    usedBins.push(b)
    progress((k + 1) / BIN_LADDER.length)
  })
  return { bins: BIN_LADDER, validMse, usedBins }
}
