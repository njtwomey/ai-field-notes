/**
 * ADBench-style synthetic anomaly types (Han et al. 2022) on a two-component Gaussian mixture in two dimensions, with
 * the exact log likelihood ratio of anomaly to normal at every point (the Neyman–Pearson oracle score).
 *
 * Stands in for a missing engine generator (`anomalyTypes` in OMAI_ENGINE_GAPS.md, section evaluation-1). ADBench fits
 * its mixture to the normal rows of a real data set; here the mixture is fixed, so every density is known exactly.
 * Composed from omai-engine: `multivariateNormal` and `mixture` sample and score, keys come from `keyFromPath`.
 */

import { multivariateNormal, normal, type Distribution } from 'omai-engine/dists'
import { mixture } from 'omai-engine/dists/compose'
import { keyFromPath, split, uniform } from 'omai-engine/random'
import { toArray, toFlat } from 'omai-engine/tensor'
import { ANOMALY_TYPES, type AnomalyType } from './comparison'

/** A Gaussian mixture: weights [K], means [K][2], covariances [K][2][2]. */
export interface MixtureSpec {
  readonly weights: readonly number[]
  readonly means: readonly (readonly number[])[]
  readonly covariances: readonly (readonly (readonly number[])[])[]
}

/**
 * The normal data: a correlated cluster (weight 0.6) and a tighter, anti-correlated one (weight 0.4). The weights,
 * means and covariances are the truths the note quotes.
 */
export const NORMAL: MixtureSpec = {
  weights: [0.6, 0.4],
  means: [
    [-1.5, -0.5],
    [1.5, 1],
  ],
  covariances: [
    [
      [1, 0.8],
      [0.8, 1],
    ],
    [
      [0.3, -0.15],
      [-0.15, 0.3],
    ],
  ],
}

/** ADBench's scale factors: covariances ×5 (local), feature range ×1.1 (global), means ×5 (clustered). */
export const ALPHA = { local: 5, global: 1.1, clustered: 5 } as const

/** One generated data set: rows, labels (1 anomaly, 0 normal) and the oracle score log p₁(x) − log p₀(x). */
export interface AnomalySet {
  readonly x: number[][]
  readonly y: number[]
  readonly oracle: number[]
}

const scaled = (spec: MixtureSpec, covariance: number, mean: number): MixtureSpec => ({
  weights: spec.weights,
  means: spec.means.map((m) => m.map((v) => v * mean)),
  covariances: spec.covariances.map((c) => c.map((row) => row.map((v) => v * covariance))),
})

/** The mixture as an engine distribution over rows of [2]. */
function mixtureOf(spec: MixtureSpec): Distribution {
  return mixture(
    { probs: [...spec.weights] },
    spec.means.map((m, k) => multivariateNormal([...m], { covariance: spec.covariances[k].map((r) => [...r]) })),
  )
}

/** The marginal of feature j: a one-dimensional mixture of the components' marginals. */
function marginalOf(spec: MixtureSpec, j: number): Distribution {
  return mixture(
    { probs: [...spec.weights] },
    spec.means.map((m, k) => normal(m[j], Math.sqrt(spec.covariances[k][j][j]))),
  )
}

const rows = (d: Distribution, seed: number, path: number[], n: number): number[][] =>
  n === 0 ? [] : (toArray(d.sample(keyFromPath(seed, ...path), [n])) as number[][])

const logProbs = (d: Distribution, x: number[][] | number[]): number[] => (x.length === 0 ? [] : toFlat(d.logProb(x)))

/** Options of {@link anomalySet}. */
export interface AnomalySetOptions {
  /** Total rows, normal plus anomalous (default 400). */
  readonly n?: number
  /** The fraction of rows that are anomalies, in (0, 0.5) (default 0.05). */
  readonly contamination?: number
  /** Integer seed. */
  readonly seed?: number
  /** The normal mixture (default {@link NORMAL}). */
  readonly spec?: MixtureSpec
}

/**
 * Draw normal rows from the mixture and anomalies of one ADBench type, with labels and the oracle score.
 *
 * - local: the mixture with every covariance scaled by 5, so anomalies overlap the clusters' edges;
 * - global: uniform on the box [1.1 min, 1.1 max] of each feature of the normal rows;
 * - dependency: each feature drawn independently from its normal marginal, which breaks the correlation;
 * - clustered: the mixture with every mean scaled by 5, so anomalies form their own tight groups.
 *
 * @returns Rows (normal first, then anomalies), labels and log p₁(x) − log p₀(x).
 */
export function anomalySet(type: AnomalyType, options: AnomalySetOptions = {}): AnomalySet {
  const { n = 400, contamination = 0.05, seed = 0, spec = NORMAL } = options
  const typeIndex = ANOMALY_TYPES.indexOf(type)
  const m = Math.max(1, Math.round(contamination * n))
  const p0 = mixtureOf(spec)
  const normals = rows(p0, seed, [typeIndex, 0], n - m)
  let anomalies: number[][]
  let logP1: (x: number[][]) => number[]
  if (type === 'local' || type === 'clustered') {
    const p1 = mixtureOf(type === 'local' ? scaled(spec, ALPHA.local, 1) : scaled(spec, 1, ALPHA.clustered))
    anomalies = rows(p1, seed, [typeIndex, 1], m)
    logP1 = (x) => logProbs(p1, x)
  } else if (type === 'global') {
    const lo = [0, 1].map((j) => ALPHA.global * Math.min(...normals.map((r) => r[j])))
    const hi = [0, 1].map((j) => ALPHA.global * Math.max(...normals.map((r) => r[j])))
    const [k0, k1] = split(keyFromPath(seed, typeIndex, 1), 2)
    const u0 = toFlat(uniform(k0, [m], { low: lo[0], high: hi[0] }))
    const u1 = toFlat(uniform(k1, [m], { low: lo[1], high: hi[1] }))
    anomalies = u0.map((v, i) => [v, u1[i]])
    const logArea = -Math.log((hi[0] - lo[0]) * (hi[1] - lo[1]))
    logP1 = (x) =>
      x.map((r) => (r[0] >= lo[0] && r[0] <= hi[0] && r[1] >= lo[1] && r[1] <= hi[1] ? logArea : -Infinity))
  } else {
    // Two independent draws from the normal mixture; feature 0 from the first, feature 1 from the second.
    const a = rows(p0, seed, [typeIndex, 1], m)
    const b = rows(p0, seed, [typeIndex, 2], m)
    anomalies = a.map((r, i) => [r[0], b[i][1]])
    const marginals = [marginalOf(spec, 0), marginalOf(spec, 1)]
    logP1 = (x) => {
      const l0 = logProbs(
        marginals[0],
        x.map((r) => r[0]),
      )
      const l1 = logProbs(
        marginals[1],
        x.map((r) => r[1]),
      )
      return l0.map((v, i) => v + l1[i])
    }
  }
  const x = [...normals, ...anomalies]
  const y = [...normals.map(() => 0), ...anomalies.map(() => 1)]
  const l1 = logP1(x)
  const l0 = logProbs(p0, x)
  return { x, y, oracle: l1.map((v, i) => v - l0[i]) }
}
