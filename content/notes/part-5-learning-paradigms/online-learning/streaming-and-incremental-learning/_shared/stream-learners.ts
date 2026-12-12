/**
 * Learners and evaluation on drifting classification streams, composed from engine calls for the figures of
 * `online-bagging-and-boosting` and `evaluating-learners-on-data-streams`.
 *
 * The stream is the engine's `stream` (concept shift, two classes, standard normal features): each concept is a
 * linear rule, the class of larger score w_c . x, and a drift moves to a new rule drawn independently of the old one.
 * With label noise `noise`, a label is replaced by a uniformly random class with that probability.
 *
 * The base learner is the engine's Hoeffding tree (`hoeffdingTreeAlgorithm`). Two stand-ins for missing engine
 * functions live here (OMAI_ENGINE_GAPS.md, streaming-and-incremental-learning-1):
 * - {@link streamTree}: teach a Hoeffding tree one chosen example a chosen number of times, the `learnOne(x, y,
 *   weight)` that online bagging and boosting need. It drives the engine algorithm's own `step` with the state's
 *   example counter set to the example's row, once per copy.
 * - {@link onlineAdwin}: push one error bit at a time into the engine's ADWIN (`adwinAlgorithm`), whose public form
 *   takes the whole stream up front. It steps an ADWIN over the two-value stream [0, 1] with the counter set to the bit,
 *   and drops the per-step histories the batch runner keeps.
 * And the prequential estimates of Gama et al. (2013): {@link fadingAverage} (the engine's exponentially weighted mean
 * `ewmMean`, or the running mean at fading factor 1), and two stand-ins for missing evaluation functions,
 * {@link windowAverage} (the error over a sliding window that is shorter at the start) and {@link kappaTemporal}
 * (Zliobaite et al. 2015).
 */
import { type DataStream, stream, type StreamDrift } from 'omai-engine/data'
import { adwinAlgorithm, type AdwinState } from 'omai-engine/learn'
import { keyFromPath, normal } from 'omai-engine/random'
import { ewmMean } from 'omai-engine/stats'
import { cumsum, toArray, toFlat } from 'omai-engine/tensor'
import { nullTracer, startRun, stepContext } from 'omai-engine/trace'
import {
  hoeffdingTreeAlgorithm,
  type HoeffdingOptions,
  type HoeffdingState,
  hoeffdingTreeOf,
  predictTree,
} from 'omai-engine/trees'

/** The settings of a drifting stream. */
export interface StreamSettings {
  readonly drift: StreamDrift
  readonly length: number
  /** Features of each example. */
  readonly dim: number
  /** The chance a label is replaced by a random class. */
  readonly noise: number
  readonly seed: number
}

/** A drifting stream's rows in arrival order, its drift points and the engine stream that made them. */
export interface StreamRows {
  readonly x: number[][]
  readonly y: number[]
  readonly changepoints: number[]
  readonly source: DataStream
}

/**
 * A two-class concept-shift stream from the engine's `stream`: two drifts at a third and two thirds of the stream
 * (abrupt, or gradual and incremental over a tenth of it), or a concept that returns every quarter (recurring).
 */
export function driftingStream(s: StreamSettings): StreamRows {
  const source = stream(keyFromPath(s.seed, 1), {
    task: 'classification',
    shift: 'concept',
    drift: s.drift,
    length: s.length,
    dim: s.dim,
    noise: s.noise,
    ...(s.drift === 'recurring' ? { period: Math.round(s.length / 4) } : { count: 2 }),
    ...(s.drift === 'gradual' || s.drift === 'incremental' ? { width: Math.round(s.length / 10) } : {}),
  })
  const x: number[][] = []
  const y: number[] = []
  for (let t = 0; t < s.length; t++) {
    const b = source.next(t)
    x.push(Array.from(toFlat(b.x)))
    y.push(toFlat(b.y)[0] ?? 0)
  }
  return { x, y, changepoints: [...source.truth.changepoints], source }
}

/**
 * The Hoeffding tree settings of every figure, tuned for streams of a few thousand examples: a leaf tries to split
 * every 50 examples, with confidence 1 - 10^-3, and splits anyway once the bound is below 0.1.
 */
export const TREE: HoeffdingOptions = {
  gracePeriod: 50,
  delta: 1e-3,
  tieThreshold: 0.1,
  criterion: 'entropy',
  nSplitPoints: 10,
  minBranchFraction: 0.01,
  categorical: [],
  passes: 1,
}

/** A Hoeffding tree that can be taught any row of the stream any number of times, and asked for a class. */
export interface StreamTree {
  init(): HoeffdingState
  /** The state after learning row `t` `times` times (0 leaves it unchanged). */
  teach(state: HoeffdingState, t: number, times: number): HoeffdingState
  /** The class the tree gives `x`: the majority class of its leaf (0 for an empty tree). */
  predict(state: HoeffdingState, x: readonly number[]): number
}

/** Stand-in for the engine Hoeffding tree's missing `learnOne(x, y, weight)`, over the rows of a stream. */
export function streamTree(rows: StreamRows, options: HoeffdingOptions = TREE): StreamTree {
  const alg = hoeffdingTreeAlgorithm({ x: rows.x, y: rows.y }, options)
  const ctx = stepContext(0, keyFromPath(0, 0), startRun(nullTracer, { name: 'hoeffding', seed: 0, config: {} }))
  const info = { classes: [0, 1], nFeatures: rows.x[0]?.length ?? 1 }
  return {
    init: () => alg.init(keyFromPath(0, 0)),
    teach: (state, t, times) => {
      let s = state
      // The algorithm learns the row its counter points at; point it at row t once per copy.
      for (let i = 0; i < times; i++) s = alg.step({ ...s, seen: t }, ctx)
      return s
    },
    predict: (state, x) => {
      if (state.nodes.length === 1 && !(state.nodes[0]?.counts ?? []).some((c) => c > 0)) return 0
      return toFlat(predictTree(hoeffdingTreeOf(state, info), [x as number[]]))[0] ?? 0
    },
  }
}

/** An ADWIN detector fed one bounded value at a time. */
export interface OnlineAdwin {
  init(): AdwinState
  /** Add a 0/1 value; `drift` is true when the window was cut. */
  push(state: AdwinState, bit: 0 | 1): { state: AdwinState; drift: boolean }
  /** The mean of the current window (0 when empty). */
  estimate(state: AdwinState): number
}

/** Stand-in for a push interface to the engine's ADWIN (`adwinAlgorithm` takes its whole stream up front). */
export function onlineAdwin(delta = 0.002): OnlineAdwin {
  // Over the stream [0, 1], the value at index b is b itself.
  const alg = adwinAlgorithm([0, 1], { delta })
  const ctx = stepContext(0, keyFromPath(0, 0), startRun(nullTracer, { name: 'adwin', seed: 0, config: {} }))
  return {
    init: () => alg.init(keyFromPath(0, 0)),
    push: (state, bit) => {
      const next = alg.step(
        { ...state, t: bit, statuses: [], statistics: [], thresholds: [], warnings: [], drifts: [], windowSizes: [] },
        ctx,
      )
      return { state: next, drift: next.status === 'drift' }
    },
    estimate: (state) => (state.totalCount > 0 ? state.totalSum / state.totalCount : 0),
  }
}

/**
 * The prequential average with a fading factor alpha in (0, 1]: S_t = v_t + alpha S_(t-1), N_t = 1 + alpha N_(t-1),
 * E_t = S_t / N_t. It is the engine's adjusted exponentially weighted mean (`ewmMean`) with smoothing 1 - alpha, and
 * at alpha = 1, where that smoothing is zero, the running mean (engine `cumsum` over the count).
 */
export function fadingAverage(values: readonly number[], alpha: number): number[] {
  if (values.length === 0) return []
  if (alpha >= 1) return Array.from(toFlat(cumsum([...values])), (s, i) => s / (i + 1))
  return Array.from(toFlat(ewmMean([...values], { alpha: 1 - alpha, adjust: true })))
}

/** The mean of the last `width` values at each step (fewer at the start). */
export function windowAverage(values: readonly number[], width: number): number[] {
  let s = 0
  return values.map((v, i) => {
    s += v
    if (i >= width) s -= values[i - width] ?? 0
    return s / Math.min(i + 1, width)
  })
}

/**
 * Accuracy p, the persistent classifier's accuracy p_per (it predicts the previous label) and the Kappa-Temporal
 * statistic (p - p_per) / (1 - p_per), all over the steps after the first. Stand-in for a missing engine
 * `kappaTemporal`.
 */
export function kappaTemporal(
  labels: readonly number[],
  predictions: readonly number[],
): { accuracy: number; persistent: number; kappaTemporal: number } {
  let right = 0
  let same = 0
  const n = labels.length - 1
  for (let t = 1; t < labels.length; t++) {
    if (predictions[t] === labels[t]) right++
    if (labels[t - 1] === labels[t]) same++
  }
  const accuracy = n > 0 ? right / n : 0
  const persistent = n > 0 ? same / n : 0
  return { accuracy, persistent, kappaTemporal: persistent < 1 ? (accuracy - persistent) / (1 - persistent) : 0 }
}

/** Test inputs drawn as the stream draws them (standard normal), for scoring a model against a concept. */
export function testInputs(seed: number, n: number, dim: number): number[][] {
  return toArray(normal(keyFromPath(seed, 9), [n, dim])) as number[][]
}
