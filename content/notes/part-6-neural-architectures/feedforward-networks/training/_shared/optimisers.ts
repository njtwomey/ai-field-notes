/**
 * Two-dimensional test surfaces for the optimiser notes in this category, and the engine's first-order optimisers
 * (`omai-engine/optim`) run on them.
 */
import {
  adagrad,
  adam,
  amsgrad,
  applyUpdates,
  nadam,
  rmsprop,
  sgd,
  type GradientTransformation,
} from 'omai-engine/optim'
import { tensor, toFlat, type Value } from 'omai-engine/tensor'

export type Vec = [number, number]
export type LossAndGrad = (p: Vec) => { loss: number; grad: Vec }

export type SurfaceId = 'valley' | 'rotated' | 'rosenbrock'

export type Surface = {
  id: SurfaceId
  label: string
  f: LossAndGrad
  xRange: Vec
  yRange: Vec
  start: Vec
  minimum: Vec
  /** Default step size for SGD, momentum and Nesterov. */
  eta: number
  /** Default step size for AdaGrad, RMSProp and Adam. */
  alpha: number
}

/** Condition number of the quadratic valleys: curvature 1 along one axis, 25 along the other. */
export const KAPPA = 25

const valley: LossAndGrad = ([x, y]) => ({ loss: 0.5 * (x * x + KAPPA * y * y), grad: [x, KAPPA * y] })

const C = Math.SQRT1_2
/** The valley rotated by 45°: evaluate at the rotated point u = Rᵀp, rotate the gradient back. */
const rotated: LossAndGrad = ([x, y]) => {
  const u = C * x + C * y
  const v = -C * x + C * y
  const { loss, grad } = valley([u, v])
  return { loss, grad: [C * grad[0] - C * grad[1], C * grad[0] + C * grad[1]] }
}

/** Rosenbrock's function with the curved valley's steepness 10 rather than 100. */
const rosenbrock: LossAndGrad = ([x, y]) => {
  const r = y - x * x
  return { loss: (1 - x) ** 2 + 10 * r * r, grad: [-2 * (1 - x) - 40 * x * r, 20 * r] }
}

export const SURFACES: Surface[] = [
  {
    id: 'valley',
    label: 'valley',
    f: valley,
    xRange: [-3, 3],
    yRange: [-2, 2],
    start: [-2.5, 1],
    minimum: [0, 0],
    eta: 0.03,
    alpha: 0.1,
  },
  {
    id: 'rotated',
    label: 'rotated valley',
    f: rotated,
    xRange: [-3, 3],
    yRange: [-2, 2],
    // The axis-aligned start rotated by 45°, so the SGD family traces a rotated copy of its valley path.
    start: [-2.47, -1.06],
    minimum: [0, 0],
    eta: 0.03,
    alpha: 0.1,
  },
  {
    id: 'rosenbrock',
    label: 'Rosenbrock',
    f: rosenbrock,
    xRange: [-2, 2],
    yRange: [-1, 3],
    start: [-1.2, 1.5],
    minimum: [1, 1],
    eta: 0.01,
    alpha: 0.1,
  },
]

export type OptimiserId = 'sgd' | 'momentum' | 'nesterov' | 'adagrad' | 'rmsprop' | 'adam' | 'amsgrad' | 'nadam'

export const OPTIMISERS: { id: OptimiserId; label: string; adaptive: boolean }[] = [
  { id: 'sgd', label: 'SGD', adaptive: false },
  { id: 'momentum', label: 'momentum', adaptive: false },
  { id: 'nesterov', label: 'Nesterov', adaptive: false },
  { id: 'adagrad', label: 'AdaGrad', adaptive: true },
  { id: 'rmsprop', label: 'RMSProp', adaptive: true },
  { id: 'adam', label: 'Adam', adaptive: true },
  { id: 'amsgrad', label: 'AMSGrad', adaptive: true },
  { id: 'nadam', label: 'NAdam', adaptive: true },
]

/** The optimisers a figure offers unless it asks for others: the six of the momentum and adaptive-method notes. */
export const CORE_OPTIMISERS: OptimiserId[] = ['sgd', 'momentum', 'nesterov', 'adagrad', 'rmsprop', 'adam']

export const BETA = 0.9
export const RHO = 0.9
export const BETA2 = 0.999
const EPS = 1e-8
const DIVERGED = 1e8

/**
 * The engine optimiser for an id: `sgd` (plain, with momentum β, or with Nesterov momentum β; β defaults to 0.9),
 * `adagrad`, `rmsprop` (decay ρ), `adam` (β₁ = β, β₂), `amsgrad` (Adam over the running maximum of the second
 * moment) and `nadam` (Adam with a Nesterov look-ahead in the first moment, PyTorch's momentum decay ψ = 0.004), each
 * with ε = 10⁻⁸ added to the root of the second moment. The engine's momentum keeps v ← βv + g and steps θ ← θ − ηv,
 * which for a constant η is the note's v ← βv − ηg, θ ← θ + v with v scaled by −η. Its Nesterov form evaluates the
 * gradient at the current iterate and steps along g + βv, which is the look-ahead form rewritten in the look-ahead
 * point's coordinates.
 */
export function engineOptimiser(id: OptimiserId, lr: number, beta = BETA): GradientTransformation {
  switch (id) {
    case 'sgd':
      return sgd({ learningRate: lr })
    case 'momentum':
      return sgd({ learningRate: lr, momentum: beta })
    case 'nesterov':
      return sgd({ learningRate: lr, momentum: beta, nesterov: true })
    case 'adagrad':
      return adagrad({ learningRate: lr, eps: EPS })
    case 'rmsprop':
      return rmsprop({ learningRate: lr, decay: RHO, eps: EPS })
    case 'adam':
      return adam({ learningRate: lr, b1: BETA, b2: BETA2, eps: EPS })
    case 'amsgrad':
      return amsgrad({ learningRate: lr, b1: BETA, b2: BETA2, eps: EPS })
    case 'nadam':
      return nadam({ learningRate: lr, b1: BETA, b2: BETA2, eps: EPS })
  }
}

export type Run = { path: Vec[]; losses: number[]; diverged: boolean }

/**
 * Run an engine optimiser for `steps` steps from `start` on a surface, applying each update with `applyUpdates`;
 * `beta` is the momentum coefficient of momentum and Nesterov.
 */
export function optimise(f: LossAndGrad, start: Vec, opt: OptimiserId, lr: number, steps: number, beta = BETA): Run {
  const transform = engineOptimiser(opt, lr, beta)
  let params: Value = tensor(start)
  let state = transform.init(params)
  const path: Vec[] = [[start[0], start[1]]]
  const losses = [f(start).loss]
  for (let t = 0; t < steps; t++) {
    const here = toFlat(params)
    const out = transform.update(tensor(f([Number(here[0]), Number(here[1])]).grad), state, params)
    state = out.state
    params = applyUpdates(params, out.updates) as Value
    const next = toFlat(params)
    const p: Vec = [Number(next[0]), Number(next[1])]
    const loss = f(p).loss
    if (!Number.isFinite(loss) || loss > DIVERGED) return { path, losses, diverged: true }
    path.push(p)
    losses.push(loss)
  }
  return { path, losses, diverged: false }
}

/** First step at which the loss falls below `tol`, or undefined if it never does. */
export function stepsTo(losses: number[], tol: number): number | undefined {
  const i = losses.findIndex((l) => l < tol)
  return i === -1 ? undefined : i
}
