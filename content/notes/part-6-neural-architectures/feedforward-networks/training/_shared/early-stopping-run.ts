/**
 * Validation curves of an over-parameterised network, for the early-stopping note, composed from engine calls: two
 * periods of a sine with noise (`sineCurve`), 20 training and 20 validation points drawn independently, a network
 * with two hidden tanh layers (`mlp`) trained by full-batch Adam (`adam`) with `fit`, and readouts after every epoch
 * of the training loss, the validation loss and the network's prediction on a grid (from which its distance to the true
 * function is computed). The stopping rule applied to the recorded validation curve is the one of the engine's
 * `earlyStopping` and `bestCheckpoint` callbacks; `stoppingRule` stands in for the engine's missing replay of that
 * rule on a recorded series (`earlyStoppingPoint`, sketched in OMAI_ENGINE_GAPS.md under training-3).
 */
import { generate, xy } from 'omai-engine/data'
import { sineCurve } from 'omai-engine/datasets'
import { mse } from 'omai-engine/losses'
import { fit, mlp, Tanh } from 'omai-engine/nn'
import { adam } from 'omai-engine/optim'
import { foldIn, keyFromPath } from 'omai-engine/random'
import { item, linspace, reshape, toFlat, type Value } from 'omai-engine/tensor'

export const N_POINTS = 20
export const FREQUENCY = 2
const GRID = 60

export interface CurveInput {
  readonly noise: number
  readonly width: number
  readonly epochs: number
  readonly learningRate: number
  readonly seed: number
}

export interface CurveStudy {
  /** Epochs 0 … epochs. */
  readonly epochs: number[]
  readonly train: number[]
  readonly validation: number[]
  /** Mean squared distance from the true function on a grid. */
  readonly test: number[]
  readonly grid: number[]
  /** The network's prediction on the grid after each epoch. */
  readonly fits: number[][]
  readonly truth: number[]
  readonly x: number[]
  readonly y: number[]
  readonly status: string
}

const flat = (v: Value): number[] => Array.from(toFlat(v), Number)

export function validationCurves(input: CurveInput, progress: (f: number) => void = () => {}): CurveStudy {
  const root = keyFromPath(0, 7400, input.seed)
  const knobs = { n: N_POINTS, noise: input.noise, frequency: FREQUENCY }
  const train = generate(sineCurve, { knobs, key: foldIn(root, 0) })
  const val = generate(sineCurve, { knobs, key: foldIn(root, 1) }).data
  const x = reshape(train.data.x, [-1, 1])
  const y = reshape(train.data.y, [-1, 1])
  const vx = reshape(val.x, [-1, 1])
  const vy = reshape(val.y, [-1, 1])
  const gx = reshape(linspace(0, 1, GRID), [-1, 1])
  const truthFn = train.truth.regressionFunction
  const gy = truthFn ? reshape(truthFn(gx), [-1, 1]) : reshape(linspace(0, 0, GRID), [-1, 1])

  const model = mlp([1, input.width, input.width, 1], { activation: () => new Tanh(), key: foldIn(root, 2) })
  const tick = Math.max(1, Math.round(input.epochs / 20))
  const result = fit(model, xy(x, y), {
    loss: mse,
    optimizer: adam({ learningRate: input.learningRate }),
    epochs: input.epochs,
    key: foldIn(root, 3),
    readouts: {
      train: { every: 1, read: (_p, scope) => item(mse(scope.apply(x), y)) },
      validation: { every: 1, read: (_p, scope) => item(mse(scope.apply(vx), vy)) },
      fit: {
        every: 1,
        read: (_p, scope) => {
          if (scope.step % tick === 0) progress(scope.step / input.epochs)
          return scope.apply(gx)
        },
      },
    },
  })
  const series = (name: string) => (result.readouts[name] ?? []).map((r) => r.value as number)
  const steps = (result.readouts['train'] ?? []).map((r) => r.step)
  const truth = flat(gy)
  const fits = (result.readouts['fit'] ?? []).map((r) => flat(r.value as Value))
  const test = fits.map((f) => f.reduce((s, v, i) => s + (v - (truth[i] ?? 0)) ** 2, 0) / Math.max(1, f.length))
  return {
    epochs: steps,
    train: series('train'),
    validation: series('validation'),
    test,
    grid: flat(gx),
    fits,
    truth,
    x: flat(x),
    y: flat(y),
    status: result.status,
  }
}

export interface Stopping {
  /** The epoch whose parameters are returned: the lowest validation loss among those evaluated before stopping. */
  readonly best: number
  /** The epoch at which training stops: `patience` evaluations after the last improvement, or the last epoch. */
  readonly stop: number
  /** Whether the patience ran out before the last epoch. */
  readonly stopped: boolean
}

/**
 * Early stopping on a recorded validation curve (index = epoch): evaluate every `every` epochs, count evaluations
 * without a strict improvement on the best so far, and stop when the count reaches `patience`.
 */
export function stoppingRule(validation: number[], every: number, patience: number): Stopping {
  let best = 0
  let bestValue = Infinity
  let waited = 0
  for (let e = every; e < validation.length; e += every) {
    const v = validation[e] ?? Infinity
    if (v < bestValue) {
      bestValue = v
      best = e
      waited = 0
    } else if (++waited >= patience) {
      return { best, stop: e, stopped: true }
    }
  }
  return { best, stop: validation.length - 1, stopped: false }
}
