/**
 * In-context linear regression for `black-box-meta-learning` (InContextRegression), composed from engine calls. It
 * stands in for a missing engine run (OMAI_ENGINE_GAPS.md, multi-task-and-meta-learning-1).
 *
 * A task draws weights w ~ N(0, I_d) and inputs x ~ N(0, I_d), with targets y = wᵀx + σε. A prompt is n context tokens
 * (x_i, y_i) ∈ R^{d+1} and a query token (x_q, 0). The model is a stack of L linear self-attention layers (a transformer
 * with the softmax, MLPs and normalisation removed, as in von Oswald et al., 2023): every token z_j is updated by
 *   z_j ← z_j + (1/n) Σ_i P e_i (e_iᵀ Q z_j),
 * with attention from the context tokens e_i only, and the prediction is the last coordinate of the query token. P and
 * Q (one pair per layer, (d+1) × (d+1)) are trained by Adam with gradients clipped to norm 1 on the query error over random tasks (engine
 * `valueAndGrad`, `chain`, `clipByGlobalNorm`, `adam`, `applyUpdates`). Baselines on the same prompts: least squares and ridge regression with
 * λ = σ² (the posterior mean, Bayes-optimal for this prior), from the engine's `solve`, and one step of gradient
 * descent from w = 0.
 */
import { valueAndGrad } from 'omai-engine/autodiff'
import { ridgeSolve } from 'omai-engine/kernel-methods'
import { adam, applyUpdates, chain, clipByGlobalNorm } from 'omai-engine/optim'
import { foldIn, Generator, keyFromPath } from 'omai-engine/random'
import {
  add,
  concat,
  div,
  matmul,
  mean,
  mul,
  reshape,
  sliceAxis,
  square,
  sub,
  swapaxes,
  tensor,
  toArray,
  toFlat,
  type Value,
  zeros,
} from 'omai-engine/tensor'

export interface Prompts {
  /** Context tokens [B, n, d + 1]. */
  readonly context: number[][][]
  /** Query inputs [B, d]. */
  readonly xq: number[][]
  /** Query targets [B]. */
  readonly yq: number[]
}

/** B random regression prompts of n context examples in d dimensions with noise σ. */
export function samplePrompts(
  key: ReturnType<typeof keyFromPath>,
  b: number,
  n: number,
  d: number,
  sigma: number,
): Prompts {
  const r = new Generator(key)
  const draw = (shape: number[]) => toArray(r.normal(shape)) as number[][]
  const w = draw([b, d])
  const x = toArray(r.normal([b, n + 1, d])) as number[][][]
  const e = draw([b, n + 1])
  const y = x.map((xs, i) =>
    xs.map((xi, j) => xi.reduce((s, v, c) => s + v * (w[i]?.[c] ?? 0), 0) + sigma * (e[i]?.[j] ?? 0)),
  )
  return {
    context: x.map((xs, i) => xs.slice(0, n).map((xi, j) => [...xi, y[i]?.[j] ?? 0])),
    xq: x.map((xs) => xs[n] ?? []),
    yq: y.map((ys) => ys[n] ?? 0),
  }
}

export type LsaParams = { P: Value; Q: Value }[]

/** Initial layers: small random P and Q. */
export function initLsa(layers: number, d: number, seed: number): LsaParams {
  const r = new Generator(keyFromPath(seed, 5))
  return Array.from({ length: layers }, () => ({
    P: mul(0.1, r.normal([d + 1, d + 1])),
    Q: mul(0.1, r.normal([d + 1, d + 1])),
  }))
}

/** The model's predictions for a batch of prompts, [B]. */
export function lsaPredict(params: LsaParams, context: Value, xq: Value, b: number, n: number, d: number): Value {
  const query = concat([reshape(xq, [b, 1, d]), zeros([b, 1, 1])], 2)
  let z = concat([context, query], 1)
  for (const { P, Q } of params) {
    const e = sliceAxis(z, 1, 0, n)
    // scores[b, i, j] = e_iᵀ Q z_j; delta[b, :, j] = (1/n) Σ_i e_i scores[b, i, j]; update z_j += P delta_j.
    const scores = matmul(matmul(e, Q), swapaxes(z, 1, 2))
    const delta = div(matmul(swapaxes(e, 1, 2), scores), n)
    z = add(z, swapaxes(matmul(P, delta), 1, 2))
  }
  return reshape(sliceAxis(sliceAxis(z, 1, n, n + 1), 2, d, d + 1), [b])
}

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
export function trainLsa(o: TrainOptions, progress?: (f: number) => void): { params: LsaParams; losses: number[] } {
  let params = initLsa(o.layers, o.d, o.seed)
  const opt = chain(clipByGlobalNorm(1), adam({ learningRate: o.rate }))
  let state = opt.init(params)
  const losses: number[] = []
  for (let s = 0; s < o.steps; s++) {
    const key = keyFromPath(o.seed, 6, s)
    const span = o.maxContext - o.minContext + 1
    const n = o.minContext + Math.floor(span * (toFlat(new Generator(foldIn(key, 0)).uniform([]))[0] ?? 0))
    const p = samplePrompts(foldIn(key, 1), o.batch, n, o.d, o.sigma)
    const ctx = tensor(p.context)
    const xq = tensor(p.xq)
    const yq = tensor(p.yq)
    const { value, grad } = valueAndGrad((q: LsaParams) =>
      mean(square(sub(lsaPredict(q, ctx, xq, o.batch, n, o.d), yq))),
    )(params)
    losses.push(toFlat(value)[0] ?? NaN)
    const u = opt.update(grad, state, params)
    state = u.state
    params = applyUpdates(params, u.updates) as LsaParams
    if (progress && (s + 1) % 50 === 0) progress((s + 1) / o.steps)
  }
  return { params, losses }
}

/** Ridge regression on one prompt's context, the prediction at its query (λ → 0 gives least squares). */
export function ridgePredict(context: number[][], xq: number[], lambda: number): number {
  const d = xq.length
  const { weights } = ridgeSolve(
    context.map((r) => r.slice(0, d)),
    context.map((r) => r[d] ?? 0),
    lambda,
  )
  return xq.reduce((s, v, i) => s + v * (weights[i] ?? 0), 0)
}

/** One gradient step from w = 0 on the mean squared error with step η: w = (2η/n) Σ y_i x_i. */
export function oneStepPredict(context: number[][], xq: number[], eta: number): number {
  const d = xq.length
  const n = context.length
  const w = Array.from(
    { length: d },
    (_, i) => ((2 * eta) / n) * context.reduce((s, r) => s + (r[i] ?? 0) * (r[d] ?? 0), 0),
  )
  return xq.reduce((s, v, i) => s + v * (w[i] ?? 0), 0)
}

export type Learner = 'transformer' | 'least-squares' | 'ridge' | 'one-step'

/** Mean squared query error of each learner for context lengths 1 … maxContext, on the same test prompts. */
export function evaluate(
  params: LsaParams,
  o: { d: number; sigma: number; maxContext: number; prompts: number; seed: number },
): Record<Learner, number[]> {
  const out: Record<Learner, number[]> = { transformer: [], 'least-squares': [], ridge: [], 'one-step': [] }
  for (let n = 1; n <= o.maxContext; n++) {
    const p = samplePrompts(keyFromPath(o.seed, 8, n), o.prompts, n, o.d, o.sigma)
    const pred = toFlat(lsaPredict(params, tensor(p.context), tensor(p.xq), o.prompts, n, o.d))
    const err = (f: (i: number) => number) => p.yq.reduce((s, y, i) => s + (f(i) - y) ** 2, 0) / o.prompts
    out.transformer.push(err((i) => pred[i] ?? 0))
    out['least-squares'].push(err((i) => ridgePredict(p.context[i] ?? [], p.xq[i] ?? [], 1e-8)))
    out.ridge.push(err((i) => ridgePredict(p.context[i] ?? [], p.xq[i] ?? [], Math.max(1e-8, o.sigma ** 2))))
    out['one-step'].push(err((i) => oneStepPredict(p.context[i] ?? [], p.xq[i] ?? [], (0.5 * n) / (n + o.d + 1))))
  }
  return out
}
