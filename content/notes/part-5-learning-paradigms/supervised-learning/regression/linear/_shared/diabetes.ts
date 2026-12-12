/**
 * The diabetes data of Efron et al. (2004) as the linear-model notes use it: features standardised with
 * `standardScaler`, target centred. Each `*Data` function computes one figure's paths on the engine and caches it.
 * The data, the ridge, elastic-net and LARS paths and the exact elastic-net optima come from omai. The SGD runs are
 * scikit-learn `SGDRegressor` passes composed from omai's optimisers (`sgd`, `sgdCumulativeL1`), one pass per epoch
 * in an order from omai's keyed `permutation`.
 */
import { diabetes } from 'omai-engine/datasets'
import { ridgeDegreesOfFreedom } from 'omai-engine/learn'
import { standardScaler } from 'omai-engine/learn/preprocessing'
import { enetPath as omaiEnetPath, larsPath, linearModel, ridgePath } from 'omai-engine/linear'
import { lstsq, svdvals } from 'omai-engine/numerics/linalg'
import {
  addDecayedWeights,
  applyUpdates,
  chain,
  incrementalUpdate,
  multiTransform,
  sgd,
  sgdCumulativeL1,
  type GradientTransformation,
  type LearningRate,
} from 'omai-engine/optim'
import { foldIn, keyFromPath, permutation, type Key } from 'omai-engine/random'
import {
  abs,
  item,
  matmul,
  mean,
  square,
  sub,
  sum,
  tensor,
  toArray,
  toFlat as omaiToFlat,
  type Tensor,
} from 'omai-engine/tensor'

/** Coefficients of a regularised fit along a grid of penalty values. */
export interface CoefficientPath {
  features: string[]
  /** Penalty values, decreasing: from all-zero (or near) to least penalised. */
  penalty: number[]
  /** Indexed [feature][penalty index]. */
  coef: number[][]
}

/** A piecewise-linear path given by its knots; coefficients are linear in ‖w‖₁ between consecutive knots. */
export interface KnotPath {
  l1Norm: number[]
  alphas: number[]
  /** Indexed [feature][knot]. */
  coef: number[][]
  /** Features entering or leaving the active set, in order, with the penalty at that knot. */
  events: { knot: number; alpha: number; feature: number; kind: 'enter' | 'drop' }[]
}

const once = <T>(f: () => T): (() => T) => {
  let value: T | undefined
  return () => (value ??= f())
}

/** Rows indexed [penalty][feature] turned into [feature][penalty]. */
const byFeature = (coefs: readonly (readonly number[])[], d: number) =>
  Array.from({ length: d }, (_, j) => coefs.map((row) => row[j]))

/** Standardised features (442 × 10, as rows), centred target and feature names. */
export const diabetesData = once(() => {
  const raw = diabetes()
  const x = toArray(standardScaler().fit({ x: raw.x }).transform(raw.x)) as number[][]
  const target = omaiToFlat(raw.y)
  const mean = target.reduce((a, b) => a + b, 0) / target.length
  const y = target.map((v) => v - mean)
  return { x, y, n: target.length, features: [...raw.featureNames] }
})

/** The least-squares weights (the data are centred, so no intercept is needed). */
const olsWeights = once(() => {
  const { x, y } = diabetesData()
  return omaiToFlat(lstsq(x, y))
})

/** Ridge path over 71 λ from 10⁵ to 10⁻², with the effective degrees of freedom and the OLS solution. */
export const ridgePathData = once(() => {
  const { x, y, features } = diabetesData()
  const lambdas = Array.from({ length: 71 }, (_, k) => 10 ** (5 - (7 * k) / 70))
  const path = ridgePath({ x, y }, lambdas, false)
  const singular = svdvals(x)
  return {
    path: {
      features,
      penalty: [...path.alphas],
      coef: byFeature(path.coefs, features.length),
    } satisfies CoefficientPath,
    dof: lambdas.map((l) => ridgeDegreesOfFreedom(singular, l, true)),
    ols: olsWeights(),
  }
})

/** The elastic-net path for mixing ratio ρ on the default grid: 81 α over four decades below α_max. */
const enetPath = (l1Ratio: number): CoefficientPath & { nonzero: number[] } => {
  const { x, y, features } = diabetesData()
  // 81 penalties log-spaced over four decades below alpha_max, as before; a tighter coordinate-descent tolerance than
  // omai's default 1e-4 keeps the path within 1e-4 of the converged one (relative to the largest coefficient).
  const path = omaiEnetPath({ x, y }, { l1Ratio, nAlphas: 81, eps: 1e-4, fitIntercept: false, tol: 1e-6 })
  return {
    features,
    penalty: [...path.alphas],
    coef: byFeature(path.coefs, features.length),
    nonzero: path.coefs.map((row) => row.filter((v) => v !== 0).length),
  }
}

/** The lasso path with the OLS solution. */
export const lassoPathData = once(() => ({ path: enetPath(1), ols: olsWeights() }))

/** Elastic-net paths for mixing ratios 0.1, 0.5, 0.9 and 1 (the lasso). */
export const L1_RATIOS = [0.1, 0.5, 0.9, 1]
export const elasticNetPathsData = once(() => L1_RATIOS.map(enetPath))

/** LARS and LARS–lasso paths. */
export const larsPathsData = once(() => {
  const { x, y, features } = diabetesData()
  const knots = (method: 'lar' | 'lasso'): KnotPath => {
    const path = larsPath({ x, y }, { method, fitIntercept: false })
    return {
      l1Norm: path.coefs.map((w) => w.reduce((a, v) => a + Math.abs(v), 0)),
      alphas: [...path.alphas],
      coef: byFeature(path.coefs, features.length),
      // Event i happens at knot i, where the path leaves it.
      events: path.events.map((e, i) => ({
        knot: i,
        alpha: path.alphas[i],
        feature: e.feature,
        kind: e.kind === 'leave' ? ('drop' as const) : ('enter' as const),
      })),
    }
  }
  return { features, lar: knots('lar'), lasso: knots('lasso') }
})

/** One SGD run, recorded after each epoch, against the exact minimiser of the same objective. */
export interface SgdRun {
  label: string
  /** Indexed [feature][epoch]; epoch 0 is the zero start. */
  coef: number[][]
  exact: number[]
  /** Objective minus the exact optimum at each epoch. */
  gap: number[]
  zeros: number[]
  exactZeros: number
}

export const SGD_ALPHA = 1
export const SGD_L1_RATIO = 0.5
export const SGD_EPOCHS = 60

/** One configuration of the SGD figure. `order` picks the keyed visiting order, so two runs can share one. */
interface SgdConfig {
  label: string
  penalty: 'l2' | 'l1' | 'elasticnet'
  schedule: 'invscaling' | 'constant'
  l1Handling: 'cumulative' | 'subgradient'
  average: boolean
  order: number
}

/** The runs of the SGD note, in the order of the figure's run menu. */
export const SGD_RUNS: readonly SgdConfig[] = [
  { label: 'ridge (l2)', penalty: 'l2', schedule: 'invscaling', l1Handling: 'cumulative', average: false, order: 0 },
  { label: 'lasso (l1)', penalty: 'l1', schedule: 'invscaling', l1Handling: 'cumulative', average: false, order: 1 },
  {
    label: 'elastic net',
    penalty: 'elasticnet',
    schedule: 'invscaling',
    l1Handling: 'cumulative',
    average: false,
    order: 2,
  },
  {
    label: 'lasso, constant step',
    penalty: 'l1',
    schedule: 'constant',
    l1Handling: 'cumulative',
    average: false,
    order: 3,
  },
  {
    label: 'lasso, plain subgradient',
    penalty: 'l1',
    schedule: 'invscaling',
    l1Handling: 'subgradient',
    average: false,
    order: 4,
  },
  {
    label: 'ridge, constant step',
    penalty: 'l2',
    schedule: 'constant',
    l1Handling: 'cumulative',
    average: false,
    order: 5,
  },
  {
    label: 'ridge, constant step, averaged',
    penalty: 'l2',
    schedule: 'constant',
    l1Handling: 'cumulative',
    average: true,
    order: 5,
  },
]

/** scikit-learn's SGDRegressor defaults: η₀ = 0.01 and the invscaling exponent 0.25. */
const ETA0 = 0.01
const POWER_T = 0.25

/**
 * The elastic-net objective (1/2n)‖y − Xw − b‖² + α(ρ‖w‖₁ + (1 − ρ)/2 ‖w‖²), the scaling of omai's `linearModel`
 * (scikit-learn's ElasticNet), on the engine.
 */
function enetObjective(x: number[][], y: number[], w: number[], b: number, l1Ratio: number): number {
  const r = sub(sub(y, matmul(x, w)), b)
  const loss = item(mean(square(r))) / 2
  return loss + SGD_ALPHA * (l1Ratio * item(sum(abs(w))) + ((1 - l1Ratio) / 2) * item(sum(square(w))))
}

type SgdParams = { w: Tensor; b: Tensor }

/**
 * The optimiser of the weights for one configuration, all from omai: `sgd` with weight decay α for ridge; the
 * cumulative-penalty L1 update `sgdCumulativeL1` (Tsuruoka et al. 2009) with strength αρ, after
 * `addDecayedWeights` for the elastic net's L2 part; plain `sgd` for the subgradient run, whose sign term is part of
 * the gradient.
 */
function weightOptimiser(config: SgdConfig, l1Ratio: number, learningRate: LearningRate): GradientTransformation {
  if (l1Ratio === 0) return sgd({ learningRate, weightDecay: SGD_ALPHA })
  if (config.l1Handling === 'subgradient') return sgd({ learningRate })
  const l1 = sgdCumulativeL1({ learningRate, l1: SGD_ALPHA * l1Ratio, lazy: false })
  return l1Ratio < 1 ? chain(addDecayedWeights(SGD_ALPHA * (1 - l1Ratio)), l1) : l1
}

/**
 * Penalised least squares by SGD as scikit-learn's `SGDRegressor` (`loss='squared_error'`), on omai's optimisers:
 * each epoch visits every row once, in the order `permutation(foldIn(key, epoch), n)`; the weights take the
 * configuration's optimiser and the unpenalised intercept plain `sgd` (one `multiTransform`). The step size is
 * η₀ / t^0.25 (invscaling, t the rows visited so far plus one) or η₀ (constant). An averaged run reports the running
 * mean of all iterates (omai's `incrementalUpdate` with weight 1/t). Returns the weights and intercept after each
 * epoch, the zero start first.
 */
function sgdRun(
  x: number[][],
  y: number[],
  config: SgdConfig,
  l1Ratio: number,
  key: Key,
): { w: number[]; b: number }[] {
  const n = y.length
  const d = x[0].length
  const learningRate: LearningRate =
    config.schedule === 'constant' ? ETA0 : (step: number) => ETA0 / (step + 1) ** POWER_T
  const optimiser = multiTransform(
    { penalised: weightOptimiser(config, l1Ratio, learningRate), free: sgd({ learningRate }) },
    { w: 'penalised', b: 'free' },
  )
  let params: SgdParams = { w: tensor(new Array<number>(d).fill(0)), b: tensor([0]) }
  let state = optimiser.init(params)
  let average = params
  let steps = 0
  const flat = (p: SgdParams) => ({ w: omaiToFlat(p.w), b: omaiToFlat(p.b)[0] })
  const states = [flat(params)]
  for (let epoch = 0; epoch < SGD_EPOCHS; epoch++) {
    for (const i of omaiToFlat(permutation(foldIn(key, epoch), n))) {
      const { w, b } = flat(params)
      const row = x[i]
      let p = b
      for (let j = 0; j < d; j++) p += w[j] * row[j]
      const r = y[i] - p
      // The gradient of the sample's loss (y − p)²/2, plus the L1 subgradient αρ sign(w) for the naive run.
      const subgradient = config.l1Handling === 'subgradient' ? SGD_ALPHA * l1Ratio : 0
      const grads = { w: tensor(row.map((v, j) => -r * v + subgradient * Math.sign(w[j]))), b: tensor([-r]) }
      const step = optimiser.update(grads, state, params)
      state = step.state
      params = applyUpdates(params, step.updates) as SgdParams
      steps++
      if (config.average) average = incrementalUpdate(params, average, 1 / steps) as SgdParams
    }
    states.push(flat(config.average ? average : params))
  }
  return states
}

/** The figure's data: the features and one run per entry of `SGD_RUNS`. */
export interface SgdStudy {
  features: string[]
  runs: SgdRun[]
}

/**
 * The SGD runs of the SGD note (about 1.5 s on the engine, so the figure runs it in the stage worker). Each penalty's
 * exact minimiser is omai's `linearModel` with ρ = 0 (ridge), 1 (lasso) or the elastic net's ρ; the data are centred,
 * so no intercept is needed.
 */
export function sgdStudy(progress: (fraction: number) => void = () => {}): SgdStudy {
  const { x, y, features } = diabetesData()
  const runs = SGD_RUNS.map((config, k): SgdRun => {
    const l1Ratio = config.penalty === 'l2' ? 0 : config.penalty === 'l1' ? 1 : SGD_L1_RATIO
    const exact = [
      ...linearModel({ alpha: SGD_ALPHA, l1Ratio, fitIntercept: false, tol: 1e-12, maxIter: 100000 }).fit({ x, y })
        .params.coef,
    ]
    const best = enetObjective(x, y, exact, 0, l1Ratio)
    const states = sgdRun(x, y, config, l1Ratio, keyFromPath(0, 'sgd-for-linear-models', 'run', config.order))
    progress((k + 1) / SGD_RUNS.length)
    return {
      label: config.label,
      coef: features.map((_, j) => states.map((s) => s.w[j])),
      exact,
      gap: states.map((s) => Math.max(enetObjective(x, y, s.w, s.b, l1Ratio) - best, 1e-12)),
      zeros: states.map((s) => s.w.filter((v) => v === 0).length),
      exactZeros: exact.filter((v) => v === 0).length,
    }
  })
  return { features, runs }
}
