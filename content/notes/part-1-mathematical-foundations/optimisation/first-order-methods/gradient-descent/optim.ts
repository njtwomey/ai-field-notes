/** Gradient descent and heavy-ball momentum runs for the widgets in this note, on the engine's optimisers. */
import { minimizer, sgd } from 'omai-engine/optim'
import { tensor, toFlat, type Value } from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'
import type { Objective, Vec } from './surfaces'

export type Trajectory = { path: Vec[]; losses: number[]; diverged: boolean }

/** Loss above which a run stops and is reported as diverged. */
export const DIVERGED = 1e8

/**
 * `steps` steps from `start` with step size `lr`: plain gradient descent when `beta` is 0, else heavy-ball momentum
 * (the engine's SGD with momentum, v ← βv + ∇L, θ ← θ − ηv, which is the note's v ← βv − η∇L, θ ← θ + v with v
 * rescaled by −η). There is no gradient-norm test, so every run takes its full budget unless its loss passes
 * `DIVERGED` (or stops being finite); the path starts at `start` and keeps the state that diverged.
 */
export function descend(f: Objective, start: Vec, lr: number, steps: number, beta = 0): Trajectory {
  const optimiser = sgd(beta === 0 ? { learningRate: lr } : { learningRate: lr, momentum: beta })
  const alg = minimizer((theta) => f(theta as Value), tensor(start), optimiser)
  const path: Vec[] = []
  const losses: number[] = []
  let diverged = false
  for (const { state } of iterate(alg, { maxSteps: steps })) {
    const [w, b] = toFlat(state.params as Value)
    path.push([w, b])
    losses.push(state.value)
    if (!(state.value <= DIVERGED)) {
      diverged = true
      break
    }
  }
  return { path, losses, diverged }
}

/** L − L*, floored so that a log axis stays finite once a run has converged. */
export const excess = (losses: number[], optimum: number) => losses.map((l) => Math.max(l - optimum, 1e-12))

/** Round a clicked grid coordinate to the slider precision. */
export const snap = (v: number) => Math.round(v * 100) / 100

/** Snap a dragged coordinate and keep it within the plotted grid's axis values. */
export const inGrid = (v: number, axis: number[]) => snap(Math.min(Math.max(v, axis[0]), axis[axis.length - 1]))
