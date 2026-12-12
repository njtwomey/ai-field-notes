/**
 * The out-of-distribution figure's training run, in the stage worker: the classifier of `_shared/outOfDistribution`
 * trained on three Gaussian classes (with outlier exposure when λ > 0), its feature reference, the four scores of 300
 * held-out in-distribution points, and each score over a grid read as its percentile among those held-out scores.
 */
import type { SavedState } from 'omai-engine/nn'
import {
  classData,
  type FeatureReference,
  featureReference,
  type Labelled,
  MAP_AXIS,
  MAP_GRID,
  oodScores,
  percentiles,
  restore,
  SCORE_NAMES,
  type ScoreName,
  type Scores,
  type TrainInput,
  trainClassifier,
} from '../_shared/outOfDistribution'

export interface OodResult {
  readonly input: TrainInput
  readonly state: SavedState
  readonly train: Labelled
  readonly auxiliary: number[][]
  readonly accuracy: number
  readonly ref: FeatureReference
  /** The scores of the held-out in-distribution points: the negatives of every ROC curve. */
  readonly held: Scores
  /** Each score on the grid as its percentile among the held-out scores; rows run up the x₂ axis. */
  readonly maps: Record<ScoreName, number[][]>
}

/** Trains the classifier and scores the grid. */
export function oodRun(input: TrainInput, progress: (fraction: number) => void): OodResult {
  const trained = trainClassifier(input, (f) => progress(0.9 * f))
  const net = restore(input.hidden, trained.state)
  const ref = featureReference(net.features(trained.train.x), trained.train.y)
  const heldOut = classData(input.seed, 1, 100).x
  const held = oodScores(net.logits(heldOut), net.features(heldOut), ref)
  const grid = MAP_AXIS.flatMap((y) => MAP_AXIS.map((x) => [x, y]))
  const scores = oodScores(net.logits(grid), net.features(grid), ref)
  const maps = Object.fromEntries(
    SCORE_NAMES.map((s) => {
      const p = percentiles(scores[s], held[s])
      return [s, MAP_AXIS.map((_, r) => p.slice(r * MAP_GRID, (r + 1) * MAP_GRID))]
    }),
  ) as Record<ScoreName, number[][]>
  progress(1)
  return {
    input,
    state: trained.state,
    train: trained.train,
    auxiliary: trained.auxiliary,
    accuracy: trained.accuracy,
    ref,
    held,
    maps,
  }
}
