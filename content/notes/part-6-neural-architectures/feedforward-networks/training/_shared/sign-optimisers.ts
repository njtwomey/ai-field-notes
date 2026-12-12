/**
 * Sign-based optimisers beside SGD with momentum and Adam on the two-parameter test surfaces of `optimisers.ts`, for
 * the Lion note. Every optimiser is the engine's gradient transformation (`sgd` with momentum, `adam`, `signSgd`
 * with momentum, which is signum, and `lion`), applied to the surface's gradient by `applyUpdates`; the step size is a
 * constant or the engine's `cosineDecay` to zero over the run.
 */
import {
  adam,
  applyUpdates,
  cosineDecay,
  lion,
  sgd,
  signSgd,
  type GradientTransformation,
  type LearningRate,
} from 'omai-engine/optim'
import { tensor, toFlat, type Value } from 'omai-engine/tensor'
import type { LossAndGrad, Run, Vec } from './optimisers'

export type SignFamilyId = 'momentum' | 'adam' | 'signum' | 'lion'

export const SIGN_FAMILY: { id: SignFamilyId; label: string; sign: boolean }[] = [
  { id: 'momentum', label: 'SGD + momentum', sign: false },
  { id: 'adam', label: 'Adam', sign: false },
  { id: 'signum', label: 'signum', sign: true },
  { id: 'lion', label: 'Lion', sign: true },
]

/** The engine optimiser for an id, with β = 0.9 for momentum and signum and Lion's defaults (0.9, 0.99). */
export function signFamilyOptimiser(id: SignFamilyId, rate: LearningRate): GradientTransformation {
  switch (id) {
    case 'momentum':
      return sgd({ learningRate: rate, momentum: 0.9 })
    case 'adam':
      return adam({ learningRate: rate })
    case 'signum':
      return signSgd({ learningRate: rate, momentum: 0.9 })
    case 'lion':
      return lion({ learningRate: rate, b1: 0.9, b2: 0.99, weightDecay: 0 })
  }
}

const DIVERGED = 1e8

/**
 * Run an optimiser for `steps` steps from `start`, with a constant step size or a cosine decay to zero over the run.
 */
export function runSignFamily(
  f: LossAndGrad,
  start: Vec,
  id: SignFamilyId,
  lr: number,
  steps: number,
  decay: boolean,
): Run {
  const opt = signFamilyOptimiser(id, decay ? cosineDecay(lr, steps) : lr)
  let params: Value = tensor(start)
  let state = opt.init(params)
  const path: Vec[] = [[start[0], start[1]]]
  const losses = [f(start).loss]
  for (let t = 0; t < steps; t++) {
    const p = toFlat(params)
    const here: Vec = [Number(p[0]), Number(p[1])]
    const out = opt.update(tensor(f(here).grad), state, params)
    state = out.state
    params = applyUpdates(params, out.updates) as Value
    const q = toFlat(params)
    const next: Vec = [Number(q[0]), Number(q[1])]
    const loss = f(next).loss
    if (!Number.isFinite(loss) || loss > DIVERGED) return { path, losses, diverged: true }
    path.push(next)
    losses.push(loss)
  }
  return { path, losses, diverged: false }
}
