/**
 * Mixture discriminant analysis and the study of its figure. `mixtureDiscriminant` stands in for a missing engine
 * estimator (OMAI_ENGINE_GAPS.md, generative-classifiers-1): each class is a mixture of `perClass` Gaussian subclasses
 * that share one covariance across all subclasses of all classes, fitted by expectation-maximisation. It is composed
 * from omai's mixture pieces: k-means within each class for the start, `componentLogDensities` and
 * `normaliseLogDensities` for the E-step (restricted to the subclasses of each point's own class) and
 * `gaussianMStep` with tied covariances for the M-step.
 */
import { kMeans } from 'omai-engine/cluster'
import { generate } from 'omai-engine/data'
import { makeBlobs, moons, xor } from 'omai-engine/datasets'
import { discriminantAnalysis, matrixView } from 'omai-engine/learn'
import {
  componentLogDensities,
  gaussianMStep,
  type MixtureParameters,
  normaliseLogDensities,
} from 'omai-engine/mixture'
import { keyFromPath } from 'omai-engine/random'
import { toArray, toFlat } from 'omai-engine/tensor'

/** A fitted mixture discriminant: K × R subclasses (class k owns components kR … kR + R − 1). */
export interface MdaFit {
  readonly params: MixtureParameters
  readonly classes: number
  readonly perClass: number
  /** Mean log likelihood of the training points under their own class's mixture (plus log prior), per EM step. */
  readonly trace: number[]
}

/**
 * Fit mixture discriminant analysis by EM. The global weight of subclass (k, r) is its share of all points, so the
 * weights of class k sum to its prior n_k / n.
 */
export function mixtureDiscriminant(
  x: number[][],
  y: number[],
  options: { perClass: number; iterations?: number; seed?: number },
): MdaFit {
  const R = options.perClass
  const K = Math.max(...y) + 1
  const resp = x.map(() => new Array<number>(K * R).fill(0))
  for (let k = 0; k < K; k++) {
    const rows = y.flatMap((c, i) => (c === k ? [i] : []))
    const labels =
      R === 1
        ? rows.map(() => 0)
        : kMeans
            .with({ nClusters: R, nInit: 3 })
            .fit({ x: rows.map((i) => x[i]) }, { key: keyFromPath(options.seed ?? 0, k) }).params.labels
    rows.forEach((i, j) => (resp[i][k * R + labels[j]] = 1))
  }
  const m = matrixView(x, 'mda')
  let params = gaussianMStep(m, resp, 'tied', 1e-6)
  const trace: number[] = []
  for (let t = 0; t < (options.iterations ?? 60); t++) {
    const own = componentLogDensities(x, params.weights, params.means, params.covariances).map((row, i) =>
      row.map((v, c) => (Math.floor(c / R) === y[i] ? v : -Infinity)),
    )
    const step = normaliseLogDensities(own)
    trace.push(step.logNorm.reduce((a, b) => a + b, 0) / x.length)
    params = gaussianMStep(m, step.resp, 'tied', 1e-6)
    if (t > 0 && Math.abs(trace[t] - trace[t - 1]) < 1e-7) break
  }
  return { params, classes: K, perClass: R, trace }
}

/** Class posteriors `[rows][K]`: the subclass responsibilities summed within each class. */
export function mdaPredictProba(fit: MdaFit, rows: number[][]): number[][] {
  const { params, classes, perClass } = fit
  const { resp } = normaliseLogDensities(componentLogDensities(rows, params.weights, params.means, params.covariances))
  return resp.map((r) =>
    Array.from({ length: classes }, (_, k) => r.slice(k * perClass, (k + 1) * perClass).reduce((a, b) => a + b, 0)),
  )
}

export type MdaDataset = 'moons' | 'xor' | 'stripes'

/** The view of each dataset: [lo, hi] on both axes. */
export const MDA_VIEW: Record<MdaDataset, { x: [number, number]; y: [number, number] }> = {
  moons: { x: [-1.6, 2.6], y: [-1.1, 1.6] },
  xor: { x: [-2.8, 2.8], y: [-2.8, 2.8] },
  stripes: { x: [-3.6, 3.6], y: [-1.8, 1.8] },
}

/** Stripes: four blobs on the x-axis whose classes alternate, so each class is two clusters with the same spread. */
const STRIPE_CENTRES = [
  [-2.4, 0],
  [-0.8, 0],
  [0.8, 0],
  [2.4, 0],
]
const STRIPE_SD = 0.45

/** The Bayes error of the stripes on the given points: the class with the larger true mixture density wins. */
function stripesBayesError(x: number[][], y: number[]): number {
  const cov = [
    [STRIPE_SD ** 2, 0],
    [0, STRIPE_SD ** 2],
  ]
  const { resp } = normaliseLogDensities(
    componentLogDensities(x, [0.25, 0.25, 0.25, 0.25], STRIPE_CENTRES, [cov, cov, cov, cov]),
  )
  return y.filter((c, i) => (resp[i][1] + resp[i][3] > 0.5 ? 1 : 0) !== c).length / y.length
}

const sample = (dataset: MdaDataset, n: number, seed: number, part: number) => {
  if (dataset === 'stripes') {
    const d = makeBlobs(keyFromPath(21, seed, part), {
      centers: STRIPE_CENTRES,
      counts: [n / 4, n / 4, n / 4, n / 4],
      sd: STRIPE_SD,
    }).data
    const x = toArray(d.x) as number[][]
    const y = Array.from(toFlat(d.y)).map((c) => c % 2)
    return { x, y, bayes: stripesBayesError(x, y) }
  }
  const key = keyFromPath(21, seed, part)
  const g =
    dataset === 'moons'
      ? generate(moons, { knobs: { n, noise: 0.15, spacing: 'random' }, key })
      : generate(xor, { knobs: { n, separation: 1, noise: 0.5 }, key })
  return {
    x: toArray(g.data.x) as number[][],
    y: Array.from(toFlat(g.data.y)),
    bayes: g.truth.bayesError ?? 0,
  }
}

export interface MdaStudy {
  readonly x: number[][]
  readonly y: number[]
  /** P(class 1 | x) on the grid, `[row along y][column along x]`, for LDA, QDA and MDA. */
  readonly surfaces: { lda: number[][]; qda: number[][]; mda: number[][] }
  readonly errors: { lda: number; qda: number; mda: number }
  readonly bayes: number
  /** The fitted subclass means of each class. */
  readonly centres: number[][][]
  readonly emSteps: number
}

/** LDA, QDA and MDA with `perClass` subclasses fitted to one sample; surfaces on the grid and errors on 4,000 fresh points. */
export function mdaStudy(
  dataset: MdaDataset,
  perClass: number,
  seed: number,
  gx: readonly number[],
  gy: readonly number[],
): MdaStudy {
  const train = sample(dataset, 200, seed, 0)
  const test = sample(dataset, 4000, 0, 1)
  const grid = gy.flatMap((v) => gx.map((u) => [u, v]))
  const surface = (p: number[][]) => gy.map((_, i) => gx.map((__, j) => p[i * gx.length + j][1]))
  const error = (p: number[][]) => test.y.filter((c, i) => (p[i][1] > 0.5 ? 1 : 0) !== c).length / test.y.length
  const gaussian = (covariance: 'pooled' | 'class') => {
    const f = discriminantAnalysis({ covariance }).fit({ x: train.x, y: train.y })
    const proba = (rows: number[][]) => toArray(f.predictProba(rows)) as number[][]
    return { z: surface(proba(grid)), err: error(proba(test.x)) }
  }
  const lda = gaussian('pooled')
  const qda = gaussian('class')
  const fit = mixtureDiscriminant(train.x, train.y, { perClass, seed })
  const centres = [0, 1].map((k) => fit.params.means.slice(k * perClass, (k + 1) * perClass))
  return {
    x: train.x,
    y: train.y,
    surfaces: { lda: lda.z, qda: qda.z, mda: surface(mdaPredictProba(fit, grid)) },
    errors: { lda: lda.err, qda: qda.err, mda: error(mdaPredictProba(fit, test.x)) },
    bayes: test.bayes,
    centres,
    emSteps: fit.trace.length,
  }
}
