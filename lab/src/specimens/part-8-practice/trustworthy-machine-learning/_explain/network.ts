/**
 * The explanation pages' small MLP, composed from omai-engine: `linear` layers with He-uniform weights
 * (`kaimingUniform`) and zero biases, tanh or ReLU between them, trained by Adam after clipping to a global norm of 10
 * (`chain`, `clipByGlobalNorm`, `adam`) on minibatches of a binary cross-entropy on logits (one output) or a
 * cross-entropy (one output per class), plus an L2 penalty on the weights. `trainMlp` is a generator yielding its share
 * done, run in the page's worker (`mlp.worker.ts`). A trained network is plain arrays (`Mlp`), so it crosses from the
 * worker, and `mlpForward` runs it on omai values, so the explanation methods can differentiate through it.
 */
import { valueAndGrad } from 'omai-engine/autodiff'
import { binaryCrossEntropyWithLogits, crossEntropy } from 'omai-engine/losses'
import { kaimingUniform, linear, relu, zerosInit } from 'omai-engine/nn'
import { adam, applyUpdates, chain, clipByGlobalNorm, type GradientTransformation } from 'omai-engine/optim'
import { keyFromPath, randint } from 'omai-engine/random'
import { add, mul, sum, square, tanh, tensor, toArray, toFlat, type Value } from 'omai-engine/tensor'

export type Activation = 'tanh' | 'relu'

/** A dataset as plain arrays: rows of features and an integer class per row. */
export interface MlpData {
  x: number[][]
  y: number[]
}

/** What a training run is: the data, the network and the optimiser budget. */
export interface MlpSetup {
  data: MlpData
  inputs: number
  width: number
  /** Hidden layers. */
  depth: number
  activation: Activation
  steps: number
  rate: number
  l2: number
  seed: number
  /** Rows per Adam step (default 64). */
  batch?: number
}

/** A trained network: each layer's weights `[out][in]` and biases `[out]`, and the activation between layers. */
export interface Mlp {
  layers: { w: number[][]; b: number[] }[]
  activation: Activation
}

/** A saved network and the step it was saved at. */
export interface MlpCheckpoint {
  iteration: number
  net: Mlp
}

export interface MlpRun {
  checkpoints: MlpCheckpoint[]
  /** Training accuracy of the last network. */
  accuracy: number
}

type Params = { w: Value; b: Value }[]
type ParamTree = Parameters<GradientTransformation['init']>[0]

const act = (a: Activation) => (a === 'tanh' ? tanh : relu)

/**
 * The network from the output of hidden layer `from` (0: the input) to the output of hidden layer `to` (after its
 * activation; default: the logits, `[n, outputs]`).
 */
export function mlpForward(net: Mlp, x: Value, options: { from?: number; to?: number } = {}): Value {
  const L = net.layers.length
  const from = options.from ?? 0
  const to = options.to ?? L
  let h = x
  for (let i = from; i < to; i++) {
    const l = net.layers[i]
    h = linear(h, tensor(l.w), tensor(l.b))
    if (i < L - 1) h = act(net.activation)(h)
  }
  return h
}

/** The logits (or, with `from`/`to`, a part of the network) for rows of numbers. */
export const mlpRows = (
  net: Mlp,
  rows: readonly (readonly number[])[],
  options: { from?: number; to?: number } = {},
) => (rows.length === 0 ? [] : (toArray(mlpForward(net, tensor(rows.map((r) => [...r])), options)) as number[][]))

/** The first logit of each row. */
export const mlpLogit = (net: Mlp, rows: readonly (readonly number[])[]) => mlpRows(net, rows).map((r) => r[0])

/** P(y = 1) of each row (a one-output network). */
export const mlpProbability = (net: Mlp, rows: readonly (readonly number[])[]) =>
  mlpLogit(net, rows).map((z) => 1 / (1 + Math.exp(-z)))

/** The network on omai values from hidden layer `from`: a differentiable model for the explanation methods. */
export const mlpModel =
  (net: Mlp, from = 0) =>
  (x: Value): Value =>
    mlpForward(net, x, { from })

const toPlain = (p: Params, activation: Activation): Mlp => ({
  activation,
  layers: p.map((l) => ({ w: toArray(l.w) as number[][], b: Array.from(toFlat(l.b)) })),
})

/** Train a setup's MLP by Adam, yielding the share done, with 40 checkpoints from the untrained network on. */
export function* trainMlp(s: MlpSetup): Generator<number, MlpRun> {
  const n = s.data.y.length
  const classes = Math.max(2, ...s.data.y.map((v) => v + 1))
  const outputs = classes > 2 ? classes : 1
  const widths = [s.inputs, ...new Array<number>(s.depth).fill(s.width), outputs]
  const key = (...path: (string | number)[]) => keyFromPath(s.seed, 'lab/explain/mlp', ...path)
  let params: Params = widths.slice(1).map((out, i) => ({
    w: kaimingUniform(key('init', i), [out, widths[i]]),
    b: zerosInit([out]),
  }))
  const forward = (p: Params, x: Value) => {
    let h = x
    p.forEach((l, i) => {
      h = linear(h, l.w, l.b)
      if (i < p.length - 1) h = act(s.activation)(h)
    })
    return h
  }
  const opt = chain(clipByGlobalNorm(10), adam({ learningRate: s.rate }))
  let state = opt.init(params as unknown as ParamTree)
  const batch = Math.min(n, s.batch ?? 64)
  const every = Math.max(1, Math.ceil(s.steps / 39))
  const checkpoints: MlpCheckpoint[] = [{ iteration: 0, net: toPlain(params, s.activation) }]
  for (let t = 1; t <= s.steps; t++) {
    const ids = toFlat(randint(key('batch', t), [batch], 0, n))
    const xb = tensor(Array.from(ids, (i) => s.data.x[i]))
    const yb = Array.from(ids, (i) => s.data.y[i])
    const loss = (p: Params): Value => {
      const z = forward(p, xb)
      const fit =
        outputs === 1 ? binaryCrossEntropyWithLogits(z, tensor(yb.map((v) => [v]))) : crossEntropy(z, tensor(yb))
      let penalty: Value = tensor(0)
      for (const l of p) penalty = add(penalty, sum(square(l.w)))
      return add(fit, mul(s.l2, penalty))
    }
    const { grad } = valueAndGrad(loss)(params)
    const u = opt.update(grad as unknown as ParamTree, state, params as unknown as ParamTree)
    state = u.state
    params = applyUpdates(params as unknown as ParamTree, u.updates) as unknown as Params
    if (t % every === 0 || t === s.steps) checkpoints.push({ iteration: t, net: toPlain(params, s.activation) })
    if (t % 10 === 0) yield t / s.steps
  }
  const last = checkpoints[checkpoints.length - 1].net
  const logits = mlpRows(last, s.data.x)
  const correct = logits.filter((z, i) => {
    const label = outputs === 1 ? (z[0] > 0 ? 1 : 0) : z.indexOf(Math.max(...z))
    return label === s.data.y[i]
  }).length
  return { checkpoints, accuracy: correct / Math.max(1, n) }
}
