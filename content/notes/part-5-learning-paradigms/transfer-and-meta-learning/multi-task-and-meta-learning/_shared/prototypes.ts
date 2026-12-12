/**
 * Prototype classification of one few-shot episode in a two-dimensional embedding, for the figure of
 * `metric-based-few-shot-learning` (PrototypeEpisode). Composed from engine calls: episodes are engine `makeBlobs`
 * draws, and prototypes and class probabilities come from the engine `prototypeClassifier`.
 */
import { makeBlobs } from 'omai-engine/datasets'
import { prototypeClassifier } from 'omai-engine/learn'
import { keyFromPath } from 'omai-engine/random'
import { toArray } from 'omai-engine/tensor'

/** Distances a prototype classifier can use. */
export type Metric = 'sqeuclidean' | 'cosine'

/** Scale of the cosine logits, s·cos(z, c), as cosine classifiers use; without it the softmax is nearly uniform. */
export const COSINE_SCALE = 10

/** The support set of the note's worked example: 3-way 2-shot, by class. */
export const WORKED_SUPPORT: number[][][] = [
  [
    [1, 0],
    [1.4, 0.6],
  ],
  [
    [-1, 1],
    [-0.6, 1.4],
  ],
  [
    [0, -1.2],
    [0.4, -0.8],
  ],
]
/** The query of the worked example. */
export const WORKED_QUERY: [number, number] = [0.6, 0.2]

/** The prototype of each class: the mean of its support embeddings (engine `prototypeClassifier`). */
export function prototypes(support: readonly (readonly number[][])[]): number[][] {
  const x = support.flatMap((s) => s.map((p) => [...p]))
  const y = support.flatMap((s, c) => s.map(() => c))
  return prototypeClassifier().fit({ x, y }).params.prototypes
}

/**
 * Class probabilities of each point: the softmax over classes of the negative distance to each prototype (squared
 * Euclidean), or of the scaled cosine similarity (engine `prototypeClassifier`).
 */
export function classProbabilities(
  points: readonly number[][],
  protos: readonly number[][],
  metric: Metric,
): number[][] {
  if (points.length === 0) return []
  const model = prototypeClassifier({ metric, scale: metric === 'cosine' ? COSINE_SCALE : 1 }).revive({
    classes: protos.map((_, c) => c),
    prototypes: protos.map((p) => [...p]),
  })
  // The cosine is undefined at the origin, where the engine returns NaN; the figure's grid passes through it, and a
  // point with no direction is equally near every prototype.
  const uniform = protos.map(() => 1 / protos.length)
  return (toArray(model.predictProba(points as number[][])) as number[][]).map((p) =>
    p.some(Number.isNaN) ? uniform : p,
  )
}

/** The index of the largest entry. */
export const argmax = (p: readonly number[]) => p.reduce((b, v, i) => (v > (p[b] ?? -Infinity) ? i : b), 0)

/** Centre of the sampled classes: embeddings after a ReLU layer lie in the positive quadrant, away from the origin. */
export const EPISODE_CENTRE: [number, number] = [2, 2]
/** Class centres of the sampled episodes: an equilateral triangle of side 1.8 about EPISODE_CENTRE. */
const CENTRES = [0, 1, 2].map((c) => {
  const a = Math.PI / 2 + (2 * Math.PI * c) / 3
  return [
    EPISODE_CENTRE[0] + (1.8 / Math.sqrt(3)) * Math.cos(a),
    EPISODE_CENTRE[1] + (1.8 / Math.sqrt(3)) * Math.sin(a),
  ]
})

/**
 * A sampled 3-way episode in the embedding: three Gaussian classes (standard deviation 0.6) at CENTRES, `shots`
 * support and `queries` query points per class.
 */
export function sampleEpisode(
  seed: number,
  shots: number,
  queries: number,
): { support: number[][][]; queries: number[][][] } {
  const per = shots + queries
  const { data } = makeBlobs(keyFromPath(seed, 7), {
    centers: CENTRES,
    sd: 0.6,
    counts: [per, per, per],
    shuffle: false,
  })
  const x = toArray(data.x) as number[][]
  const byClass = [0, 1, 2].map((c) => x.slice(c * per, (c + 1) * per))
  return { support: byClass.map((r) => r.slice(0, shots)), queries: byClass.map((r) => r.slice(shots)) }
}

/** Fraction of an episode's queries assigned to their own class. */
export function episodeAccuracy(
  queries: readonly (readonly number[][])[],
  protos: readonly number[][],
  metric: Metric,
): number {
  let right = 0
  let total = 0
  queries.forEach((qs, c) => {
    classProbabilities(qs as number[][], protos, metric).forEach((p) => {
      if (argmax(p) === c) right++
      total++
    })
  })
  return total === 0 ? 0 : right / total
}
