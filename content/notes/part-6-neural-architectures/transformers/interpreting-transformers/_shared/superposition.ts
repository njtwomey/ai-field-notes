/**
 * The toy model of superposition (Elhage et al. 2022) for the figure of superposition-and-polysemanticity, composed from
 * engine calls: sparse features from omai-engine's `toySuperposition` dataset, n of them squeezed into m hidden
 * dimensions by `h = W x` and read back by `x_hat = ReLU(W^T h + b)`, trained with `fit` (Adam) on the
 * importance-weighted squared error. The module is a `Linear(n, m)` without bias, whose weight is W (m x n), followed
 * by a `Linear(m, n)` of which only the bias b is used: the objective ties the read-out to W^T. The best of a few
 * seeded restarts is kept, because a run can stop in a worse arrangement.
 */
import { generate } from 'omai-engine/data'
import { toySuperposition } from 'omai-engine/datasets'
import { type FitObjective, fit, functional, Linear, type Params, Sequential } from 'omai-engine/nn'
import { adam } from 'omai-engine/optim'
import { keyFromPath } from 'omai-engine/random'
import {
  add,
  matmul,
  mean,
  mul,
  relu,
  square,
  sub,
  sum,
  tensor,
  toArray,
  toFlat,
  transpose,
  type Value,
} from 'omai-engine/tensor'

/** The input of {@link superpositionRun}. */
export interface SuperpositionInput {
  /** Features n and hidden dimensions m. */
  readonly features: number
  readonly hidden: number
  /** Probability that a feature is zero in a vector. */
  readonly sparsity: number
  /** Feature i has importance decay^i. */
  readonly decay: number
  readonly steps: number
  readonly learningRate: number
  readonly restarts: number
  readonly seed: number
}

/** The trained model and its geometry. */
export interface SuperpositionResult {
  readonly input: SuperpositionInput
  /** W, m x n: column i is the direction of feature i in the hidden space. */
  readonly weights: number[][]
  readonly bias: number[]
  /** W^T W, n x n: diagonal entries are squared norms, off-diagonal ones interference. */
  readonly gram: number[][]
  /** Length of each feature's direction. */
  readonly norms: number[]
  /** Feature dimensionality ||W_i||^2 / sum_j (W_i_hat . W_j)^2: 1 for a feature with a dimension of its own. */
  readonly dimensionality: number[]
  readonly importance: number[]
  /** The importance-weighted loss of the kept run, and of every restart. */
  readonly loss: number
  readonly restartLosses: number[]
  /** The loss of reconstructing every vector as zero, for scale. */
  readonly zeroLoss: number
}

const ROWS = 512

/** Train the toy model from a few restarts and keep the one with the lowest loss (about 0.3 s per restart at 1000 steps). */
export function superpositionRun(
  input: SuperpositionInput,
  progress: (fraction: number) => void = () => {},
): SuperpositionResult {
  const n = input.features
  const m = input.hidden
  const data = generate(toySuperposition, {
    key: keyFromPath(input.seed, 0),
    knobs: { n: ROWS, features: n, sparsity: input.sparsity, decay: input.decay },
  })
  const importance = (data.truth.extra?.['importance'] as number[] | undefined) ?? Array.from({ length: n }, () => 1)
  const weight = tensor([importance])
  const reconstruct = (p: Params, x: Value): Value => {
    const W = (p['0'] as Params)['weight'] as Value
    const b = (p['1'] as Params)['bias'] as Value
    return relu(add(matmul(matmul(x, transpose(W)), W), b))
  }
  const weightedLoss = (p: Params, x: Value): Value => mean(sum(mul(square(sub(x, reconstruct(p, x))), weight), -1))
  const objective: FitObjective = (p, batch) => weightedLoss(p, batch.x)
  const all = tensor(toArray(data.data.x) as number[][])
  const zeroLoss = toFlat(mean(sum(mul(square(all), weight), -1)))[0] ?? 0
  let best: { loss: number; params: Params } | undefined
  const restartLosses: number[] = []
  const restarts = Math.max(1, Math.round(input.restarts))
  for (let r = 0; r < restarts; r++) {
    const model = new Sequential(new Linear(n, m, { bias: false }), new Linear(m, n))
    const net = functional(model)
    model.setParams(net.init(keyFromPath(input.seed, 1, r)))
    fit(model, data.data, {
      objective,
      optimizer: adam({ learningRate: input.learningRate }),
      epochs: Math.max(1, Math.round(input.steps)),
      key: keyFromPath(input.seed, 2, r),
      callbacks: [
        {
          name: 'progress',
          onEpochEnd: (ctx) => {
            if (ctx.epoch % 50 === 0) progress((r + ctx.epoch / input.steps) / restarts)
          },
        },
      ],
    })
    const loss = toFlat(weightedLoss(model.params, all))[0] ?? Number.NaN
    restartLosses.push(loss)
    if (best === undefined || loss < best.loss) best = { loss, params: model.params }
  }
  const params = best?.params ?? {}
  const weights = toArray((params['0'] as Params)['weight'] as Value) as number[][]
  const bias = Array.from(toFlat((params['1'] as Params)['bias'] as Value))
  const column = (i: number) => weights.map((row) => row[i] ?? 0)
  const dot = (a: number[], b: number[]) => a.reduce((s, v, k) => s + v * (b[k] ?? 0), 0)
  const cols = Array.from({ length: n }, (_, i) => column(i))
  const gram = cols.map((a) => cols.map((b) => dot(a, b)))
  const norms = cols.map((c) => Math.sqrt(dot(c, c)))
  const dimensionality = cols.map((c, i) => {
    const sq = dot(c, c)
    if (sq < 1e-12) return 0
    const denominator = cols.reduce((s, other) => s + dot(c, other) ** 2 / sq, 0)
    return (norms[i] ?? 0) ** 2 / denominator
  })
  return {
    input,
    weights,
    bias,
    gram,
    norms,
    dimensionality,
    importance,
    loss: best?.loss ?? Number.NaN,
    restartLosses,
    zeroLoss,
  }
}
