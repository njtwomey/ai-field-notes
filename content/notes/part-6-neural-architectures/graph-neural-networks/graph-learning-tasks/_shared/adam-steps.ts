/**
 * Full-batch Adam as a generator of steps, composed from engine calls (`valueAndGrad`, `adam`, `applyUpdates`), so
 * a figure can slice a training run between frames and checkpoint it at any step.
 */
import { valueAndGrad } from 'omai-engine/autodiff'
import { adam, applyUpdates } from 'omai-engine/optim'
import { item, type Value } from 'omai-engine/tensor'

/** One step of a run: the step count, the parameters after it and the loss at the parameters before it. */
export type AdamStep<P> = { step: number; params: P; loss: number; diverged: boolean }

/**
 * Yields the starting parameters as step 0 and then the parameters after each Adam step, until `steps` steps or a
 * non-finite loss (`diverged`, after which the run ends).
 */
export function* adamSteps<P>(
  loss: (params: P) => Value,
  start: P,
  options: { steps: number; rate: number },
): Generator<AdamStep<P>> {
  const opt = adam({ learningRate: options.rate })
  const f = valueAndGrad(loss)
  let params = start
  let state = opt.init(params)
  yield { step: 0, params, loss: NaN, diverged: false }
  for (let step = 1; step <= options.steps; step++) {
    const { value, grad } = f(params)
    const l = item(value)
    if (!Number.isFinite(l)) {
      yield { step, params, loss: l, diverged: true }
      return
    }
    const next = opt.update(grad, state, params)
    state = next.state
    params = applyUpdates(params, next.updates) as P
    yield { step, params, loss: l, diverged: false }
  }
}
