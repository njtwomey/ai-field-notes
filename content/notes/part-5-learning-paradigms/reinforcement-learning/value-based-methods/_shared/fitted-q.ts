/**
 * Fitted Q-iteration (Ernst, Geurts and Wehenkel 2005) on a fixed batch of transitions: iteration k regresses the
 * targets `r + gamma (1 - terminated) max_a' Q_k(s', a')` on the features of the logged state-action pairs with any
 * regressor, giving Q_{k+1}; Q_0 = 0. It stands in for a missing engine function (`fittedQIteration`, see
 * OMAI_ENGINE_GAPS.md); the engine has the evaluation twin, `fittedQEvaluationAlgorithm` of `omai-engine/rl`, whose
 * targets average over a fixed target policy instead of taking the maximum.
 */
import type { Predictor, Transition } from 'omai-engine/rl'

export interface FittedQOptions<O> {
  readonly nActions: number
  /** Features of a state-action pair, the regression inputs. */
  features(observation: O, action: number): readonly number[]
  /** Fit a regressor to inputs and targets at iteration k (0-based): trees, a linear model, a network. */
  fit(inputs: readonly (readonly number[])[], targets: readonly number[], iteration: number): Predictor
  /** Discount, in [0, 1). */
  readonly gamma: number
  /** The number of regressions K. */
  readonly iterations: number
}

/** One iteration of fitted Q-iteration. */
export interface FittedQStep {
  /** 1 … K: the iterate Q_k this step produced. */
  readonly iteration: number
  readonly predict: Predictor
  /** The regression targets of this iteration, one per transition. */
  readonly targets: readonly number[]
  /** The largest change of the predictions at the logged pairs since the previous iterate. */
  readonly delta: number
}

/** The action with the largest predicted value (the first on ties). */
export function greedyAction<O>(
  predict: Predictor,
  features: (observation: O, action: number) => readonly number[],
  observation: O,
  nActions: number,
): number {
  const q = predict(Array.from({ length: nActions }, (_, a) => features(observation, a)))
  let best = 0
  for (let a = 1; a < nActions; a++) if ((q[a] ?? -Infinity) > (q[best] ?? -Infinity)) best = a
  return best
}

/** The iterates Q_1 … Q_K of fitted Q-iteration, one per step of the generator. */
export function* fittedQIteration<O>(
  transitions: readonly Transition<O, number>[],
  options: FittedQOptions<O>,
): Generator<FittedQStep> {
  const { nActions, features, fit, gamma, iterations } = options
  const n = transitions.length
  const inputs = transitions.map((t) => features(t.observation, t.action))
  // The next state's pairs, action-major: block a holds (s'_i, a) for every transition i.
  const nextInputs: (readonly number[])[] = []
  for (let a = 0; a < nActions; a++) for (const t of transitions) nextInputs.push(features(t.nextObservation, a))
  let predict: Predictor | undefined
  let current: number[] = new Array<number>(n).fill(0)
  for (let k = 0; k < iterations; k++) {
    const next = predict ? predict(nextInputs) : undefined
    const targets = transitions.map((t, i) => {
      if (t.terminated || next === undefined) return t.reward
      let best = -Infinity
      for (let a = 0; a < nActions; a++) best = Math.max(best, next[a * n + i] ?? 0)
      return t.reward + gamma * best
    })
    predict = fit(inputs, targets, k)
    const fitted = predict(inputs)
    let delta = 0
    for (let i = 0; i < n; i++) delta = Math.max(delta, Math.abs((fitted[i] ?? 0) - (current[i] ?? 0)))
    current = fitted
    yield { iteration: k + 1, predict, targets, delta }
  }
}
