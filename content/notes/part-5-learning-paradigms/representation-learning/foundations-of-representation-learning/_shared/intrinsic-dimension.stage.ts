/**
 * The intrinsic-dimension figure: points on a manifold of known dimension d inside an ambient space of dimension D, with
 * Gaussian noise added to every coordinate, and three estimates of d. Two are local and come from the engine's
 * `intrinsicDimension`: the TwoNN estimator of Facco et al., from the ratio of the second to the first neighbour
 * distance, and the maximum-likelihood estimator of Levina and Bickel at each neighbourhood size k, averaged over points
 * as MacKay and Ghahramani proposed (the inverse estimates averaged, then inverted). The engine's `'mleCorrected'` divides
 * each inverse estimate by k - 2; MacKay and Ghahramani's average, unbiased for 1/d, divides by k - 1, so its curve is
 * rescaled by (k - 1) / (k - 2) (see OMAI_ENGINE_GAPS.md, omai-0.1.14 integration: :repr). The third is global: the
 * number of principal components (the engine's `pca`) needed for 95% of the variance. `dimensionStudy` runs in the
 * site's stage worker.
 */
import { pca } from 'omai-engine/decomposition'
import { swissRollEmbedding } from 'omai-engine/datasets'
import { intrinsicDimension } from 'omai-engine/manifold'
import { Generator, keyFromPath } from 'omai-engine/random'
import { toFlat } from 'omai-engine/tensor'

export type ManifoldId = 'swiss-roll' | 'sheet'

/** The ambient dimension of the curved sheet. */
export const SHEET_AMBIENT = 20
/** The largest neighbourhood size of the maximum-likelihood curve. */
export const MAX_K = 40
/** The share of the largest ratios the TwoNN fit discards. */
export const TWO_NN_DISCARD = 0.1

export interface Sample {
  /** Rows, `[n][D]`. */
  readonly x: number[][]
  /** The first intrinsic coordinate of each point, for colour. */
  readonly t: number[]
  readonly intrinsic: number
  readonly ambient: number
}

/**
 * Points on a manifold. `swiss-roll`: the engine's Swiss roll embedding, `(t cos t, h, t sin t)` with t uniform on
 * [1.5π, 4.5π] and h uniform on [0, 21], scaled by 0.1. `sheet`: a curved d-dimensional sheet in twenty dimensions,
 * coordinate j being sin(w_j · u + b_j) for u uniform on the unit cube, with a fixed random frequency vector w_j of
 * standard deviation 1.5 per entry and phase b_j. Noise of standard deviation `noise` is added to every coordinate.
 */
export function sampleManifold(id: ManifoldId, n: number, d: number, noise: number, seed: number): Sample {
  const g = new Generator(keyFromPath(seed, id === 'sheet' ? 1 : 0, n))
  let clean: number[][]
  let t: number[]
  let intrinsic: number
  if (id === 'swiss-roll') {
    const u = toFlat(g.uniform([2, n]))
    t = u.slice(0, n).map((v) => 1.5 * Math.PI * (1 + 2 * v))
    const h = u.slice(n).map((v) => 21 * v)
    const rows = toFlat(swissRollEmbedding(t, h))
    clean = Array.from({ length: n }, (_, i) => [0, 1, 2].map((j) => 0.1 * (rows[3 * i + j] ?? 0)))
    intrinsic = 2
  } else {
    const map = new Generator(keyFromPath(seed, 2, d))
    const w = toFlat(map.normal([SHEET_AMBIENT, d], 0, 1.5))
    const b = toFlat(map.uniform([SHEET_AMBIENT], 0, 2 * Math.PI))
    const u = toFlat(g.uniform([n, d]))
    clean = Array.from({ length: n }, (_, i) =>
      Array.from({ length: SHEET_AMBIENT }, (_, j) => {
        let s = b[j] ?? 0
        for (let k = 0; k < d; k++) s += (w[j * d + k] ?? 0) * (u[i * d + k] ?? 0)
        return Math.sin(s)
      }),
    )
    t = Array.from({ length: n }, (_, i) => u[i * d] ?? 0)
    intrinsic = d
  }
  const ambient = clean[0]?.length ?? 0
  const z = toFlat(g.normal([n, ambient]))
  const x = clean.map((row, i) => row.map((v, j) => v + noise * (z[i * ambient + j] ?? 0)))
  return { x, t, intrinsic, ambient }
}

export interface Estimates {
  /** The TwoNN estimate, the slope of the fit through the origin. */
  readonly twoNn: number
  /** The TwoNN plot: log of each kept ratio r2 / r1, and -log(1 - F) at its empirical quantile F = i / m (i = 1, ..., m). */
  readonly logRatio: number[]
  readonly logSurvival: number[]
  /** The same for the discarded largest ratios, without the largest of all, whose F = 1 puts it at infinity. */
  readonly droppedLogRatio: number[]
  readonly droppedLogSurvival: number[]
  /** Neighbourhood sizes k = 3, ..., MAX_K, and the maximum-likelihood estimate at each. */
  readonly ks: number[]
  readonly mle: number[]
  /** The principal components needed for 95% of the variance, and the cumulative variance ratios. */
  readonly pcaCount: number
  readonly cumulativeVariance: number[]
  /** The first two principal-component scores of each point, for a view of the data. */
  readonly view: [number[], number[]]
}

/** TwoNN, the maximum-likelihood curve over k and the PCA count for one sample. */
export function estimateDimension(x: readonly (readonly number[])[]): Estimates {
  // TwoNN: mu = r2 / r1 is Pareto with exponent d, so -log(1 - F(mu)) = d log mu. The fit leaves out the largest
  // TWO_NN_DISCARD of the ratios; the run with nothing left out gives the left-out points for the plot (the largest
  // ratio, at F = 1, has no finite value and is dropped).
  const twoNn = intrinsicDimension(x as number[][], { method: 'twoNn', discard: TWO_NN_DISCARD })
  const all = intrinsicDimension(x as number[][], { method: 'twoNn', discard: 0 }).fit
  const kept = twoNn.fit?.logRatio.length ?? 0
  const m = all?.logRatio.length ?? 0

  // Levina-Bickel at each k, the inverse estimates averaged over points and inverted (MacKay and Ghahramani).
  const ks = Array.from({ length: MAX_K - 2 }, (_, i) => i + 3)
  const curve = intrinsicDimension(x as number[][], { method: 'mleCorrected', k: ks }).curve?.dimension ?? []
  const mle = curve.map((v, i) => (v * (ks[i] - 1)) / (ks[i] - 2))

  const fit = pca.with({ nComponents: null }).fit({ x: x as number[][] })
  const ratio = fit.params.explainedVarianceRatio
  const cumulativeVariance: number[] = []
  ratio.reduce((s, r) => {
    cumulativeVariance.push(s + r)
    return s + r
  }, 0)
  const pcaCount = cumulativeVariance.findIndex((c) => c >= 0.95) + 1
  const [c0 = [], c1 = []] = fit.params.components
  const mean = fit.params.mean
  const score = (row: readonly number[], c: readonly number[]) =>
    row.reduce((s, v, j) => s + (v - (mean[j] ?? 0)) * (c[j] ?? 0), 0)

  return {
    twoNn: twoNn.dimension,
    logRatio: twoNn.fit?.logRatio ?? [],
    logSurvival: twoNn.fit?.logSurvival ?? [],
    droppedLogRatio: all?.logRatio.slice(kept, m - 1) ?? [],
    droppedLogSurvival: all?.logSurvival.slice(kept, m - 1) ?? [],
    ks,
    mle,
    pcaCount,
    cumulativeVariance,
    view: [x.map((r) => score(r, c0)), x.map((r) => score(r, c1))],
  }
}

/** What one study needs: the manifold, the sample size, the sheet's dimension, the noise and the seed. */
export interface DimensionStudyInput {
  readonly manifold: ManifoldId
  readonly n: number
  /** The sheet's intrinsic dimension (the Swiss roll's is 2). */
  readonly d: number
  readonly noise: number
  readonly seed: number
}

/** The estimates for one sample, with its colour coordinate and its true and ambient dimensions. */
export interface DimensionStudy extends Estimates {
  readonly t: number[]
  readonly intrinsic: number
  readonly ambient: number
  readonly input: DimensionStudyInput
}

/** Sample a manifold and estimate its dimension (the stage worker's entry point). */
export function dimensionStudy(input: DimensionStudyInput, progress?: (fraction: number) => void): DimensionStudy {
  const sample = sampleManifold(input.manifold, input.n, input.d, input.noise, input.seed)
  progress?.(0.2)
  const estimates = estimateDimension(sample.x)
  return { ...estimates, t: sample.t, intrinsic: sample.intrinsic, ambient: sample.ambient, input }
}
