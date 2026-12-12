/**
 * The criteria-against-k study of the choosing-the-number-of-clusters note: for three data sets (four blobs with two
 * close together, uniform noise, two moons), k-means for k = 1 to `K_MAX` scored by the mean silhouette
 * (`silhouetteScore`) and the gap statistic (`gapStatistic`), all from the engine.
 */
import { gapStatistic, kMeans } from 'omai-engine/cluster'
import { generate } from 'omai-engine/data'
import { makeBlobs, moons } from 'omai-engine/datasets'
import { silhouetteScore } from 'omai-engine/metrics'
import { keyFromPath, uniform } from 'omai-engine/random'
import { toArray } from 'omai-engine/tensor'

export type CriteriaDataset = 'blobs' | 'uniform' | 'moons'

export const CRITERIA_DATASETS = [
  { value: 'blobs', label: 'four blobs, two close together' },
  { value: 'uniform', label: 'uniform noise (no clusters)' },
  { value: 'moons', label: 'two moons' },
] as const satisfies readonly { value: CriteriaDataset; label: string }[]

/** The largest k tried, and the number of points in every data set. */
export const K_MAX = 8
export const POINTS = 200

/** The points of one data set. */
export function criteriaData(dataset: CriteriaDataset, seed: number): number[][] {
  if (dataset === 'blobs') {
    const { data } = makeBlobs(keyFromPath(seed, 41), {
      centers: [
        [0, 0],
        [6, 0],
        [3, 5],
        [4.4, 6.3],
      ],
      sd: 0.7,
      counts: [50, 50, 50, 50],
    })
    return toArray(data.x) as number[][]
  }
  if (dataset === 'uniform')
    return toArray(uniform(keyFromPath(seed, 42), [POINTS, 2], { low: 0, high: 6 })) as number[][]
  const { data } = generate(moons, { key: keyFromPath(seed, 43), knobs: { n: POINTS, noise: 0.08 } })
  return toArray(data.x) as number[][]
}

export interface CriteriaInput {
  readonly dataset: CriteriaDataset
  /** Uniform reference data sets for the gap statistic. */
  readonly references: number
  readonly seed: number
}

export interface CriteriaResult {
  readonly input: CriteriaInput
  readonly x: number[][]
  /** k = 1 … K_MAX. */
  readonly ks: number[]
  /** k-means labels for each k. */
  readonly labels: number[][]
  /** Mean silhouette per k (NaN for k = 1, where it is undefined). */
  readonly silhouette: number[]
  readonly gap: number[]
  /** The standard error s_k of each gap. */
  readonly se: number[]
  /** The k chosen by each criterion. */
  readonly bestSilhouette: number
  readonly bestGap: number
}

/** k-means for every k, the silhouette of each fit, and the gap statistic over the same ks. */
export function criteriaAgainstK(
  input: CriteriaInput,
  progress: (fraction: number) => void = () => {},
): CriteriaResult {
  const x = criteriaData(input.dataset, input.seed)
  const ks = Array.from({ length: K_MAX }, (_, i) => i + 1)
  const labels: number[][] = []
  const silhouette: number[] = []
  for (const k of ks) {
    const fit = kMeans
      .with({ nClusters: k, nInit: 5 })
      .fit({ x }, { key: keyFromPath(input.seed, 44, k), explain: false })
    const l = [...fit.params.labels]
    labels.push(l)
    silhouette.push(k === 1 ? NaN : silhouetteScore(x, l).estimate.value)
    progress((0.3 * k) / K_MAX)
  }
  const g = gapStatistic(x, ks, keyFromPath(input.seed, 45), { references: input.references, nInit: 3 })
  progress(1)
  const bestSilhouette =
    ks[silhouette.reduce((b, s, i) => (s > silhouette[b] || Number.isNaN(silhouette[b]) ? i : b), 1)]
  return { input, x, ks, labels, silhouette, gap: [...g.gap], se: [...g.se], bestSilhouette, bestGap: g.best }
}
