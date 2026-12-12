/**
 * Online bagging, online boosting and ADWIN bagging of Hoeffding trees on a drifting stream, composed from engine calls
 * for the figure of `online-bagging-and-boosting` (run in the stage worker by `online-ensembles.stage.ts`). It stands in
 * for the engine's missing `onlineBagging` and `onlineBoosting` (OMAI_ENGINE_GAPS.md,
 * streaming-and-incremental-learning-1).
 *
 * Every learner predicts each example before it learns from it (test-then-train), so the 0/1 records are prequential.
 * - `single`: one Hoeffding tree.
 * - `bagging` (Oza and Russell 2001): `members` trees; each learns each example k ~ Poisson(1) times (engine
 *   `poisson`); the ensemble predicts by majority vote.
 * - `boosting` (Oza and Russell 2001): each example starts with weight lambda = 1; member m learns it k ~
 *   Poisson(lambda) times, then lambda is scaled by N / (2 lambda_sc_m) if member m now classifies it correctly and by
 *   N / (2 lambda_sw_m) otherwise, where lambda_sc_m and lambda_sw_m sum the weights member m got right and wrong and N
 *   counts the examples so far; the ensemble votes with weights log((1 - e_m) / e_m), e_m = lambda_sw_m / (lambda_sc_m +
 *   lambda_sw_m), over the members with e_m below 1/2.
 * - `adwin` (ADWIN bagging, Bifet et al. 2009): online bagging in which each member's error bits feed an ADWIN
 *   detector; when any detector cuts its window, the member whose window shows the highest error is replaced by a
 *   fresh tree.
 */
import { poisson } from 'omai-engine/dists'
import { keyFromPath } from 'omai-engine/random'
import { toFlat } from 'omai-engine/tensor'
import type { HoeffdingState } from 'omai-engine/trees'
import type { AdwinState } from 'omai-engine/learn'
import { driftingStream, onlineAdwin, type StreamSettings, streamTree } from './stream-learners'

/** The ensemble methods of the figure. */
export type EnsembleMethod = 'single' | 'bagging' | 'boosting' | 'adwin'

export interface EnsembleInput extends StreamSettings {
  readonly members: number
}

export interface EnsembleResult {
  /** 1 where the method classified the example correctly before learning it, per method. */
  readonly correct: Record<EnsembleMethod, number[]>
  readonly changepoints: number[]
  /** The steps at which ADWIN bagging replaced a member. */
  readonly replacements: number[]
}

/** Majority vote of 0/1 predictions under weights (ties go to class 0). */
const vote = (predictions: readonly number[], weights: readonly number[]): number => {
  let one = 0
  let zero = 0
  predictions.forEach((p, i) => {
    if (p === 1) one += weights[i] ?? 0
    else zero += weights[i] ?? 0
  })
  return one > zero ? 1 : 0
}

/** Run the four methods in lockstep over one drifting stream. */
export function runEnsembles(input: EnsembleInput, progress: (fraction: number) => void = () => {}): EnsembleResult {
  const rows = driftingStream(input)
  const tree = streamTree(rows)
  const detector = onlineAdwin(0.002)
  const M = input.members
  const T = rows.y.length
  const ones = new Array<number>(M).fill(1)
  const draws = (m: number) => toFlat(poisson(1).sample(keyFromPath(input.seed, 2, m), [T]))
  const baggingCounts = Array.from({ length: M }, (_, m) => draws(m))
  const adwinCounts = Array.from({ length: M }, (_, m) => draws(M + m))

  let single = tree.init()
  let bagging: HoeffdingState[] = Array.from({ length: M }, () => tree.init())
  let boosting: HoeffdingState[] = Array.from({ length: M }, () => tree.init())
  const right = new Array<number>(M).fill(0)
  const wrong = new Array<number>(M).fill(0)
  let adwinTrees: HoeffdingState[] = Array.from({ length: M }, () => tree.init())
  let detectors: AdwinState[] = Array.from({ length: M }, () => detector.init())

  const correct: Record<EnsembleMethod, number[]> = { single: [], bagging: [], boosting: [], adwin: [] }
  const replacements: number[] = []
  for (let t = 0; t < T; t++) {
    const x = rows.x[t] ?? []
    const y = rows.y[t] ?? 0

    correct.single.push(tree.predict(single, x) === y ? 1 : 0)
    single = tree.teach(single, t, 1)

    correct.bagging.push(
      vote(
        bagging.map((s) => tree.predict(s, x)),
        ones,
      ) === y
        ? 1
        : 0,
    )
    bagging = bagging.map((s, m) => tree.teach(s, t, baggingCounts[m]?.[t] ?? 1))

    const errors = boosting.map((_, m) => wrong[m] / Math.max(1e-12, right[m] + wrong[m]))
    const weights = errors.map((e, m) =>
      right[m] + wrong[m] > 0 && e < 0.5 ? Math.log((1 - e) / Math.max(e, 1e-6)) : 0,
    )
    correct.boosting.push(
      vote(
        boosting.map((s) => tree.predict(s, x)),
        weights,
      ) === y
        ? 1
        : 0,
    )
    let lambda = 1
    boosting = boosting.map((s, m) => {
      const k = toFlat(poisson(lambda).sample(keyFromPath(input.seed, 3, m, t)))[0] ?? 0
      const next = tree.teach(s, t, Math.min(k, 50))
      const n = t + 1
      if (tree.predict(next, x) === y) {
        right[m] = right[m] + lambda
        lambda *= n / (2 * right[m])
      } else {
        wrong[m] = wrong[m] + lambda
        lambda *= n / (2 * wrong[m])
      }
      return next
    })

    const memberPredictions = adwinTrees.map((s) => tree.predict(s, x))
    correct.adwin.push(vote(memberPredictions, ones) === y ? 1 : 0)
    let alarm = false
    detectors = detectors.map((d, m) => {
      const r = detector.push(d, memberPredictions[m] === y ? 0 : 1)
      alarm ||= r.drift
      return r.state
    })
    adwinTrees = adwinTrees.map((s, m) => tree.teach(s, t, adwinCounts[m]?.[t] ?? 1))
    if (alarm) {
      let worst = 0
      detectors.forEach((d, m) => {
        if (detector.estimate(d) > detector.estimate(detectors[worst] as AdwinState)) worst = m
      })
      adwinTrees[worst] = tree.init()
      detectors[worst] = detector.init()
      replacements.push(t)
    }
    if (t % 250 === 0) progress(t / T)
  }
  progress(1)
  return { correct, changepoints: rows.changepoints, replacements }
}
