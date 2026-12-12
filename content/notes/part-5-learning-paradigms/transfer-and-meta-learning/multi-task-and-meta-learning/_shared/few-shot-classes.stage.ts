/**
 * Stage-worker entry point for the classification half of `comparing-few-shot-learning-methods` (see
 * few-shot-classes.ts for the data and the learners).
 */
import { mean, sem } from 'omai-engine/stats'
import { embedding, episodeAccuracies, type FewShotMethod, trainEmbedding } from './few-shot-classes'

export interface ClassificationInput {
  readonly ways: number
  readonly shots: number[]
  readonly steps: number
  readonly episodes: number
  readonly seed: number
}

export interface ClassificationResult {
  readonly method: FewShotMethod
  /** Mean episode accuracy per number of shots. */
  readonly mean: number[]
  /** Half-width of the 95% interval over episodes. */
  readonly half: number[]
}

export interface ClassificationComparison {
  readonly results: ClassificationResult[]
  /** Pretrained minus prototypical accuracy on the same episodes: mean and 95% half-width per number of shots. */
  readonly difference: { mean: number[]; half: number[] }
}

/** Mean and 95% half-width (1.96 standard errors) of per-episode values. */
const summary = (a: number[]) => ({ m: mean(a), h: 1.96 * sem(a) })

export interface EpisodeStudyInput {
  readonly ways: number
  readonly shots: number
  readonly queries: number
  readonly episodes: number
  readonly steps: number
  readonly seed: number
}

/** Per-episode accuracies of two learners on the same meta-test episodes. */
export interface EpisodeStudy {
  readonly pretrained: number[]
  readonly prototypical: number[]
}

/**
 * Train the pretrained and the prototypical embeddings, then score both by nearest class mean on the same sequence of
 * meta-test episodes (for few-shot-learning-evaluation, EpisodeIntervals).
 */
export function episodeStudy(input: EpisodeStudyInput, progress: (f: number) => void): EpisodeStudy {
  const pre = trainEmbedding({ method: 'pretrained', steps: input.steps, rate: 0.01, seed: input.seed }, (f) =>
    progress(0.3 * f),
  )
  const pro = trainEmbedding({ method: 'prototypical', steps: input.steps, rate: 0.01, seed: input.seed }, (f) =>
    progress(0.3 + 0.2 * f),
  )
  const o = { ways: input.ways, shots: input.shots, episodes: input.episodes, queries: input.queries, seed: input.seed }
  const pretrained = episodeAccuracies(embedding(pre, input.seed), o)
  progress(0.75)
  const prototypical = episodeAccuracies(embedding(pro, input.seed), o)
  progress(1)
  return { pretrained, prototypical }
}

/** Train the two embeddings, then score the three learners on the same test episodes for each number of shots. */
export function compareClassification(
  input: ClassificationInput,
  progress: (f: number) => void,
): ClassificationComparison {
  const pre = trainEmbedding({ method: 'pretrained', steps: input.steps, rate: 0.01, seed: input.seed }, (f) =>
    progress(0.35 * f),
  )
  const pro = trainEmbedding({ method: 'prototypical', steps: input.steps, rate: 0.01, seed: input.seed }, (f) =>
    progress(0.35 + 0.25 * f),
  )
  const maps: Record<FewShotMethod, ((x: number[][]) => number[][]) | undefined> = {
    raw: undefined,
    pretrained: embedding(pre, input.seed),
    prototypical: embedding(pro, input.seed),
  }
  const acc: Record<FewShotMethod, number[][]> = { raw: [], pretrained: [], prototypical: [] }
  input.shots.forEach((shots, i) => {
    for (const m of ['raw', 'pretrained', 'prototypical'] as const)
      acc[m].push(
        episodeAccuracies(maps[m], {
          ways: input.ways,
          shots,
          episodes: input.episodes,
          queries: 10,
          seed: input.seed,
        }),
      )
    progress(0.6 + (0.4 * (i + 1)) / input.shots.length)
  })
  const results = (['raw', 'pretrained', 'prototypical'] as const).map((method) => {
    const s = acc[method].map(summary)
    return { method, mean: s.map((v) => v.m), half: s.map((v) => v.h) }
  })
  const d = acc.pretrained.map((a, i) => summary(a.map((v, e) => v - (acc.prototypical[i]?.[e] ?? 0))))
  return { results, difference: { mean: d.map((v) => v.m), half: d.map((v) => v.h) } }
}
