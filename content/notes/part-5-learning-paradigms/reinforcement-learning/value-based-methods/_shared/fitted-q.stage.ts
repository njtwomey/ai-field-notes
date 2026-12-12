/**
 * Fitted Q-iteration on cart-pole, in the site's stage worker: a batch of transitions logged by a uniformly random
 * policy (omai `collectDataset`, `randomAgent`, `cartPole`), then K regressions (omai `fittedQIterationAlgorithm`,
 * stepped with `iterate`) with each of three engine regressors (`extraTreesRegressor`, `decisionTreeRegressor`, a ridge
 * `linearModel` on per-action linear features). After every
 * iteration the greedy policy of Q_k is run on the real environment (`evaluatePolicy`) and the fitted value of the
 * logged start states is recorded.
 */
import { collectDataset, randomAgent } from 'omai-engine/agents'
import { extraTreesRegressor } from 'omai-engine/ensembles'
import { cartPole } from 'omai-engine/environments'
import { linearModel } from 'omai-engine/linear'
import { keyFromPath } from 'omai-engine/random'
import { behaviourPolicy, evaluatePolicy, fittedQIterationAlgorithm, make, type Predictor } from 'omai-engine/rl'
import { type Tensor, toArray, type TensorLike } from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'
import { decisionTreeRegressor } from 'omai-engine/trees'

export type FqiRegressor = 'extra-trees' | 'tree' | 'linear'

export const FQI_REGRESSORS: readonly FqiRegressor[] = ['extra-trees', 'tree', 'linear']

export interface FqiInput {
  /** Episodes of random play in the batch. */
  readonly episodes: number
  /** Regressions K. */
  readonly iterations: number
  readonly gamma: number
  /** Trees in the extra-trees ensemble. */
  readonly trees: number
  /** The smallest leaf of every tree. */
  readonly minLeaf: number
  /** Greedy episodes per evaluation. */
  readonly evalEpisodes: number
  readonly seed: number
}

export interface FqiCurve {
  readonly regressor: FqiRegressor
  /** Mean undiscounted return of the greedy policy of Q_k, k = 1 … K (500 is the time limit). */
  readonly greedyReturn: number[]
  /** Mean of max_a Q_k(s, a) over the logged start states, k = 1 … K. */
  readonly startValue: number[]
}

export interface FqiResult {
  readonly input: FqiInput
  /** Transitions in the batch. */
  readonly transitions: number
  /** Mean return of the random behaviour policy in the batch. */
  readonly behaviourReturn: number
  readonly curves: FqiCurve[]
}

type Obs = readonly number[]

const ENV = make(cartPole)
const N_ACTIONS = 2

/** Tree inputs: the four state variables and the action. */
const treeFeatures = (o: Obs, a: number): number[] => [...o, a]

/** Linear inputs: a separate intercept and slope vector per action (zero in the other action's block). */
const linearFeatures = (o: Obs, a: number): number[] => {
  const block = [1, ...o]
  const zeros = block.map(() => 0)
  return a === 0 ? [...block, ...zeros] : [...zeros, ...block]
}

/** A fitted engine model's `predict` as a predictor on rows of features. */
const asPredictor =
  (predict: (x: TensorLike) => Tensor): Predictor =>
  (inputs) =>
    toArray(predict(inputs.map((r) => [...r]))) as number[]

/** The regressor of one run; the trees of iteration k (counted from 0) are keyed by k. */
function fitter(regressor: FqiRegressor, input: FqiInput) {
  let k = 0
  return (inputs: readonly (readonly number[])[], targets: readonly number[]): Predictor => {
    k += 1
    const data = { x: inputs.map((r) => [...r]), y: [...targets] }
    if (regressor === 'linear') {
      const m = linearModel({ family: 'gaussian', alpha: 1e-4, fitIntercept: false }).fit(data, { explain: false })
      return asPredictor(m.predict)
    }
    // No exposition records: nobody reads them, and they cost time at every iteration.
    const options = { key: keyFromPath(input.seed, 2, k - 1), explain: false }
    const m =
      regressor === 'extra-trees'
        ? extraTreesRegressor({ nEstimators: input.trees, minSamplesLeaf: input.minLeaf }).fit(data, options)
        : decisionTreeRegressor({ minSamplesLeaf: input.minLeaf }).fit(data, options)
    return asPredictor(m.predict)
  }
}

export function cartPoleFqi(input: FqiInput, progress: (fraction: number) => void): FqiResult {
  const behaviour = randomAgent<Obs, number>(ENV)
  const data = collectDataset(ENV, behaviourPolicy(behaviour, behaviour.init(keyFromPath(input.seed, 0))), {
    episodes: input.episodes,
    key: keyFromPath(input.seed, 1),
  })
  const starts: Obs[] = [data[0]?.observation ?? [0, 0, 0, 0]]
  data.forEach((t, i) => {
    if ((t.terminated || t.truncated) && i + 1 < data.length) starts.push(data[i + 1]!.observation)
  })
  const total = FQI_REGRESSORS.length * input.iterations
  let done = 0
  const curves = FQI_REGRESSORS.map((regressor) => {
    const features = regressor === 'linear' ? linearFeatures : treeFeatures
    const greedyReturn: number[] = []
    const startValue: number[] = []
    // tol 0: run all K regressions.
    const fqi = fittedQIterationAlgorithm(data, {
      nActions: N_ACTIONS,
      features,
      fit: fitter(regressor, input),
      gamma: input.gamma,
      tol: 0,
    })
    for (const { state } of iterate(fqi, { maxSteps: input.iterations })) {
      const predict = state.predict
      if (predict === undefined) continue
      // The greedy action, the first on ties, from one prediction of both actions.
      const policy = (o: Obs) => {
        const [q0 = 0, q1 = 0] = predict([features(o, 0), features(o, 1)])
        return q1 > q0 ? 1 : 0
      }
      // The same evaluation key for every regressor and iteration: the policies face the same start states.
      const evaluation = evaluatePolicy(ENV, policy, { episodes: input.evalEpisodes, key: keyFromPath(input.seed, 3) })
      greedyReturn.push(evaluation.meanReturn)
      const q = predict(starts.flatMap((o) => [features(o, 0), features(o, 1)]))
      let sum = 0
      for (let i = 0; i < starts.length; i++) sum += Math.max(q[2 * i] ?? 0, q[2 * i + 1] ?? 0)
      startValue.push(sum / starts.length)
      done += 1
      progress(done / total)
    }
    return { regressor, greedyReturn, startValue }
  })
  // Every step pays 1, so the mean return of the random policy is its mean episode length.
  return { input, transitions: data.length, behaviourReturn: data.length / Math.max(1, starts.length), curves }
}
