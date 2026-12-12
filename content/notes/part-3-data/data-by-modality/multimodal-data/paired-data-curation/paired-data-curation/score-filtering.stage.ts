/**
 * The scorer behind `ScoreFiltering`, run in the site's stage worker: a tiny CLIP (Radford et al., 2021) trained
 * contrastively on correct image–caption pairs, then every pool image scored against every pool caption. The paired
 * shapes come from the multimodal-representations category's `paired-shapes` module (omai `random` keys). The two
 * towers are omai `mlp` encoders (one hidden layer of 32 ReLU units, 8-D embeddings) trained by minibatch Adam
 * (`adam`, `valueAndGrad`, `applyUpdates`) on the symmetric InfoNCE of in-batch pairs (`clipLoss`) with a learned
 * log logit scale log(1/τ), starting at τ = 0.1 and capped at 1/τ = 100.
 */
import { valueAndGrad } from 'omai-engine/autodiff'
import { clipLoss } from 'omai-engine/losses'
import { functional, mlp, type Params } from 'omai-engine/nn'
import { adam, applyUpdates } from 'omai-engine/optim'
import { foldIn, keyFromPath, permutation } from 'omai-engine/random'
import {
  div,
  exp,
  matmul,
  maximum,
  minimum,
  norm,
  take,
  tensor,
  toFlat,
  transpose,
  type Value,
} from 'omai-engine/tensor'
import { pairedShapes } from '../../../../../part-5-learning-paradigms/representation-learning/multimodal-representations/_shared/paired-shapes.ts'

/** The run's settings: training length, seed, the sizes of the training set and the pool, and the held-out combinations. */
export interface ScoringInput {
  readonly steps: number
  readonly seed: number
  readonly trainN: number
  readonly poolN: number
  readonly heldOut: number
}

/** The trained scorer's view of the pool. */
export interface Scoring {
  /** Cosine similarities of pool image i and pool caption j, row-major (entry i * poolN + j). */
  readonly s: Float64Array
  /** 1 for a pool pair of a shape–colour combination the scorer never saw, else 0. */
  readonly unseen: number[]
  /** Steps the scorer was trained for. */
  readonly trainedTo: number
}

const HIDDEN = 32
const DIM = 8
const BATCH = 64
const RATE = 0.01
const INITIAL_TEMPERATURE = 0.1
const MAX_SCALE = 100

type TwoTower = { a: Params; b: Params; logScale: Value }

const unit = (z: Value): Value => div(z, maximum(norm(z, 2, 1, true), 1e-12))

/**
 * Train the scorer on `trainN` pairs of the seen combinations (key `paired-data-curation/train` of the seed) and score
 * the pool of `poolN` pairs of every combination (key `paired-data-curation/pool`). A pool pair is unseen when its
 * combination never occurs in the training pairs (the `heldOut` combinations).
 *
 * @param input - The settings.
 * @param progress - Reports the share of training steps taken.
 * @returns The similarity matrix, the unseen flags and the steps trained.
 */
export function scorePool(input: ScoringInput, progress: (fraction: number) => void): Scoring {
  const { steps, seed, trainN, poolN, heldOut } = input
  const train = pairedShapes(keyFromPath(seed, 'paired-data-curation', 'train'), { n: trainN, heldOut })
  const pool = pairedShapes(keyFromPath(seed, 'paired-data-curation', 'pool'), { n: poolN, heldOut: 0 })
  const seen = new Set(train.combination)
  const A = tensor(train.a)
  const B = tensor(train.b)
  const towerA = functional(mlp([train.a[0]?.length ?? 0, HIDDEN, DIM]))
  const towerB = functional(mlp([train.b[0]?.length ?? 0, HIDDEN, DIM]))
  const root = keyFromPath(seed, 'paired-data-curation', 'scorer')
  let params: TwoTower = {
    a: towerA.init(foldIn(root, 0)),
    b: towerB.init(foldIn(root, 1)),
    logScale: tensor([Math.log(1 / INITIAL_TEMPERATURE)]),
  }
  const loss = (p: TwoTower, a: Value, b: Value): Value =>
    clipLoss(towerA.apply(p.a, a), towerB.apply(p.b, b), { logitScale: exp(minimum(p.logScale, Math.log(MAX_SCALE))) })
  const optimizer = adam({ learningRate: RATE })
  let state = optimizer.init(params)

  const n = train.a.length
  const batch = Math.min(BATCH, n)
  const perEpoch = Math.ceil(n / batch)
  const every = Math.max(1, Math.round(steps / 20))
  let order: number[] = []
  for (let step = 1; step <= steps; step++) {
    const within = (step - 1) % perEpoch
    if (within === 0) order = toFlat(permutation(foldIn(root, 1000 + Math.floor((step - 1) / perEpoch)), n))
    const rows = tensor(order.slice(within * batch, (within + 1) * batch), { dtype: 'int32' })
    const a = take(A, rows, 0)
    const b = take(B, rows, 0)
    const { grad } = valueAndGrad((p: TwoTower) => loss(p, a, b))(params)
    const u = optimizer.update(grad, state, params)
    state = u.state
    params = applyUpdates(params, u.updates) as TwoTower
    if (step % every === 0 || step === steps) progress(step / steps)
  }

  const za = unit(towerA.apply(params.a, tensor(pool.a)))
  const zb = unit(towerB.apply(params.b, tensor(pool.b)))
  const s = Float64Array.from(toFlat(matmul(za, transpose(zb))))
  return { s, unseen: pool.combination.map((k) => (seen.has(k) ? 0 : 1)), trainedTo: steps }
}
