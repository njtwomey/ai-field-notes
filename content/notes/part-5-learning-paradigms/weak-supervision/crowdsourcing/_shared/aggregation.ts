/**
 * The aggregator study of the label-aggregation-methods note: crowds from omai-engine's `crowdLabels`, aggregated by
 * the engine's `majorityVote` and `dawidSkene` (one-coin, full and GLAD modes) and by `mace` (a stand-in), each scored
 * against the hidden truth, over a grid of one crowd setting.
 */
import { dawidSkene, majorityVote } from 'omai-engine/learn'
import { keyFromPath } from 'omai-engine/random'
import { accuracy, type CrowdKnobs, drawCrowd, mace } from './crowd'

/** The aggregators, in the order the figure draws them. */
export const AGGREGATORS = ['majority', 'oneCoin', 'full', 'glad', 'mace'] as const
export type Aggregator = (typeof AGGREGATORS)[number]

/** Which knob the sweep varies. */
export type SweepAxis = 'spammers' | 'perItem'

export const SPAMMER_GRID = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
export const PER_ITEM_GRID = [1, 2, 3, 4, 5, 6, 7, 8, 9]

/** Items and workers of every crowd in the study. */
export const ITEMS = 300
export const WORKERS = 20

export interface AggregationInput {
  readonly axis: SweepAxis
  /** The knobs held fixed; the swept one is ignored. */
  readonly perItem: number
  readonly spammers: number
  readonly adversaries: number
  readonly classes: number
  readonly skill: number
  readonly seed: number
}

export interface AggregationResult {
  /** The swept values. */
  readonly grid: number[]
  /** Accuracy against the truth of every aggregator at every grid value. */
  readonly accuracy: Record<Aggregator, number[]>
  /** Accuracy of the Bayes labels under the true confusion matrices. */
  readonly oracle: number[]
}

/** The labels of every aggregator for one votes matrix. Majority-vote ties are broken at random. */
export function aggregate(votes: number[][], classes: number, seed: number): Record<Aggregator, number[]> {
  const cls = Array.from({ length: classes }, (_, c) => c)
  const ds = (mode: 'one-coin' | 'full' | 'glad') =>
    dawidSkene({ mode, classes: cls, smoothing: 0.01, maxIter: mode === 'glad' ? 20 : 50, tol: 1e-6, mSteps: 3 }).fit({
      x: votes,
    }).labels
  return {
    majority: majorityVote(votes, { classes: cls, ties: 'random', key: keyFromPath(seed, 9) }).labels,
    oneCoin: [...ds('one-coin')],
    full: [...ds('full')],
    glad: [...ds('glad')],
    mace: mace(votes, classes).labels,
  }
}

/** Accuracy of every aggregator over the grid of the swept knob, one crowd per grid value. */
export function aggregationSweep(
  input: AggregationInput,
  progress: (fraction: number) => void = () => {},
): AggregationResult {
  const grid = input.axis === 'spammers' ? SPAMMER_GRID : PER_ITEM_GRID
  const acc: Record<Aggregator, number[]> = { majority: [], oneCoin: [], full: [], glad: [], mace: [] }
  const oracle: number[] = []
  grid.forEach((v, g) => {
    const knobs: CrowdKnobs = {
      items: ITEMS,
      workers: WORKERS,
      perItem: input.axis === 'perItem' ? v : input.perItem,
      classes: input.classes,
      skill: input.skill,
      spammers: input.axis === 'spammers' ? v : input.spammers,
      adversaries: input.adversaries,
    }
    const crowd = drawCrowd(knobs, input.seed)
    const labels = aggregate(crowd.votes, input.classes, input.seed)
    for (const a of AGGREGATORS) acc[a].push(accuracy(crowd.truth, labels[a]))
    oracle.push(accuracy(crowd.truth, crowd.oracle))
    progress((g + 1) / grid.length)
  })
  return { grid, accuracy: acc, oracle }
}
