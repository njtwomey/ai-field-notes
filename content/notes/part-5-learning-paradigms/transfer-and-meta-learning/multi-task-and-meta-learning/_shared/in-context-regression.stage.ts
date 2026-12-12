/**
 * Stage-worker entry point for the in-context regression figure of `black-box-meta-learning` (see
 * in-context-regression.ts for the tasks, the model and the baselines).
 */
import { evaluate, type Learner, trainLsa } from './in-context-regression'

/** Input dimension d of every task. */
export const DIM = 3
/** Context lengths seen in training. */
export const MIN_CONTEXT = 4
export const MAX_CONTEXT = 20

export interface InContextInput {
  readonly layers: number
  readonly sigma: number
  readonly steps: number
  readonly seed: number
}

export interface InContextResult {
  /** Mean squared query error for n = 1 … MAX_CONTEXT context examples, per learner. */
  readonly curves: Record<Learner, number[]>
  /** Training loss, averaged over blocks of 25 steps. */
  readonly loss: number[]
}

/** Train the linear-attention stack on random regression prompts and score it beside the baselines. */
export function inContextRun(input: InContextInput, progress: (f: number) => void): InContextResult {
  const r = trainLsa(
    {
      layers: input.layers,
      d: DIM,
      sigma: input.sigma,
      steps: input.steps,
      batch: 64,
      minContext: MIN_CONTEXT,
      maxContext: MAX_CONTEXT,
      rate: 0.003,
      seed: input.seed,
    },
    (f) => progress(0.95 * f),
  )
  const curves = evaluate(r.params, {
    layers: input.layers,
    d: DIM,
    sigma: input.sigma,
    maxContext: MAX_CONTEXT,
    prompts: 200,
    seed: input.seed + 1,
  })
  const loss: number[] = []
  for (let s = 0; s < r.losses.length; s += 25) {
    const block = r.losses.slice(s, s + 25)
    loss.push(block.reduce((a, b) => a + b, 0) / block.length)
  }
  progress(1)
  return { curves, loss }
}
