/**
 * The method map of the manifold-learning overview, run in the site's stage worker: one sample embedded by several
 * engine methods, each scored against the sample's true geometry by trustworthiness, continuity and the fraction of
 * neighbours kept at a few neighbourhood sizes, and by the Spearman correlation of all pairwise distances.
 */
import { coRankingMatrix } from 'omai-engine/manifold'
import { pdist } from 'omai-engine/numerics/geometry'
import { spearman } from 'omai-engine/stats'
import { toFlat } from 'omai-engine/tensor'
import { embed, mapSample, rankQuality, type MapDataId, type MethodId, type RankQuality } from '../_shared/embeddings'

/** The neighbourhood sizes K at which the rank measures are reported. */
export const QUALITY_KS = [5, 10, 20, 40] as const

/** What the stage is given. */
export interface MapInput {
  readonly data: MapDataId
  readonly n: number
  readonly k: number
  readonly tsneIter: number
  readonly umapEpochs: number
  readonly seed: number
  readonly methods: readonly MethodId[]
}

/** One method's embedding and scores, or why it has none. */
export interface MethodRun {
  /** The embedding [n, 2], empty when the method failed. */
  readonly y: number[][]
  readonly error?: string
  /** Rank measures at each of QUALITY_KS. */
  readonly quality: RankQuality[]
  /** Spearman correlation between true and embedded pairwise distances. */
  readonly rho: number
  /** Seconds the method took. */
  readonly seconds: number
}

/** The runs, with the input they answer and the sample's colours. */
export interface MapResult {
  readonly input: MapInput
  readonly colour: number[]
  readonly labelled: boolean
  readonly runs: Partial<Record<MethodId, MethodRun>>
}

/** Embed the sample with every listed method and score each embedding. */
export function methodMap(input: MapInput, progress: (fraction: number) => void): MapResult {
  const sample = mapSample(input.data, input.n, input.seed)
  const trueDistances = Array.from(toFlat(pdist(sample.truth)))
  const runs: Partial<Record<MethodId, MethodRun>> = {}
  input.methods.forEach((method, i) => {
    const start = performance.now()
    try {
      const y = embed(method, sample.x, input)
      const q = coRankingMatrix(sample.truth, y)
      runs[method] = {
        y,
        quality: QUALITY_KS.map((k) => rankQuality(q, k)),
        rho: spearman(trueDistances, Array.from(toFlat(pdist(y)))).statistic,
        seconds: (performance.now() - start) / 1000,
      }
    } catch (e) {
      runs[method] = { y: [], error: e instanceof Error ? e.message : String(e), quality: [], rho: NaN, seconds: 0 }
    }
    progress((i + 1) / input.methods.length)
  })
  return { input, colour: sample.colour, labelled: sample.labelled, runs }
}
