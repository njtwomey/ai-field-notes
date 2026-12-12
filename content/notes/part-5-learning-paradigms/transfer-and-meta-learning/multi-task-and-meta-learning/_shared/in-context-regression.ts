/**
 * In-context linear regression for `black-box-meta-learning` (InContextRegression), composed from engine calls.
 *
 * A task draws weights w ~ N(0, I_d) and inputs x ~ N(0, I_d), with targets y = wᵀx + σε. A prompt is n context tokens
 * (x_i, y_i) ∈ R^{d+1} and a query token (x_q, 0) (engine `linearRegressionPrompts`). The model is a stack of L linear
 * self-attention layers (a transformer with the softmax, MLPs and normalisation removed, as in von Oswald et al., 2023;
 * engine `linearSelfAttentionStack`): every token z_j is updated by
 *   z_j ← z_j + (1/n) Σ_i P e_i (e_iᵀ Q z_j),
 * with attention from the context tokens e_i only, and the prediction is the last coordinate of the query token (engine
 * `queryReadout`). P and Q (one pair per layer, (d+1) × (d+1)) are trained by Adam with gradients clipped to norm 1 on
 * the query error over random tasks. Baselines on the same prompts: least squares and ridge regression with λ = σ² (the
 * posterior mean, Bayes-optimal for this prior), engine `promptRidge`, and one step of gradient descent from w = 0,
 * engine `promptGradientDescent`.
 */
import { valueAndGrad } from 'omai-engine/autodiff'
import { linearRegressionPrompts, promptGradientDescent, promptRidge } from 'omai-engine/datasets'
import { linearSelfAttentionStack, type Params, queryReadout } from 'omai-engine/nn'
import { adam, applyUpdates, chain, clipByGlobalNorm } from 'omai-engine/optim'
import { foldIn, Generator, keyFromPath } from 'omai-engine/random'
import { mean, square, sub, toFlat, type Value } from 'omai-engine/tensor'

/** The linear-attention stack of `layers` layers on tokens of width d + 1. */
const stack = (layers: number, d: number, seed: number) =>
  linearSelfAttentionStack(d + 1, layers, { key: keyFromPath(seed, 5) })

/** Options of {@link trainLsa}. */
export interface TrainOptions {
  readonly layers: number
  readonly d: number
  readonly sigma: number
  readonly steps: number
  readonly batch: number
  /** Context lengths are drawn uniformly from minContext to maxContext. */
  readonly minContext: number
  readonly maxContext: number
  readonly rate: number
  readonly seed: number
}

/** Train the linear-attention stack by Adam on random prompts of random length. */
export function trainLsa(o: TrainOptions, progress?: (f: number) => void): { params: Params; losses: number[] } {
  const model = stack(o.layers, o.d, o.seed)
  let params = model.params
  const opt = chain(clipByGlobalNorm(1), adam({ learningRate: o.rate }))
  let state = opt.init(params)
  const losses: number[] = []
  for (let s = 0; s < o.steps; s++) {
    const key = keyFromPath(o.seed, 6, s)
    const span = o.maxContext - o.minContext + 1
    const n = o.minContext + Math.floor(span * (toFlat(new Generator(foldIn(key, 0)).uniform([]))[0] ?? 0))
    const p = linearRegressionPrompts({ d: o.d, n, batch: o.batch, sigma: o.sigma, key: foldIn(key, 1) })
    const { value, grad } = valueAndGrad((q: Params) =>
      mean(square(sub(queryReadout(model.apply(q, p.tokens)), p.targets))),
    )(params)
    losses.push(toFlat(value)[0] ?? NaN)
    const u = opt.update(grad, state, params)
    state = u.state
    params = applyUpdates(params, u.updates) as Params
    if (progress && (s + 1) % 50 === 0) progress((s + 1) / o.steps)
  }
  return { params, losses }
}

export type Learner = 'transformer' | 'least-squares' | 'ridge' | 'one-step'

/** Mean squared query error of each learner for context lengths 1 … maxContext, on the same test prompts. */
export function evaluate(
  params: Params,
  o: { layers: number; d: number; sigma: number; maxContext: number; prompts: number; seed: number },
): Record<Learner, number[]> {
  const model = stack(o.layers, o.d, o.seed)
  const out: Record<Learner, number[]> = { transformer: [], 'least-squares': [], ridge: [], 'one-step': [] }
  for (let n = 1; n <= o.maxContext; n++) {
    const p = linearRegressionPrompts({
      d: o.d,
      n,
      batch: o.prompts,
      sigma: o.sigma,
      key: keyFromPath(o.seed, 8, n),
    })
    const err = (pred: Value) => toFlat(mean(square(sub(pred, p.targets))))[0] ?? NaN
    out.transformer.push(err(queryReadout(model.apply(params, p.tokens))))
    out['least-squares'].push(err(promptRidge(p.tokens, 1e-8)))
    out.ridge.push(err(promptRidge(p.tokens, Math.max(1e-8, o.sigma ** 2))))
    // One step from w = 0 with the step 2η, η = n / (2 (n + d + 1)), the best single step for whitened inputs.
    out['one-step'].push(err(promptGradientDescent(p.tokens, { rate: n / (n + o.d + 1), steps: 1 })))
  }
  return out
}
