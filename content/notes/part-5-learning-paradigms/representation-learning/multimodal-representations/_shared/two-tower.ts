/**
 * Two-tower contrastive training for the toy figures of this sub-chapter, composed from engine calls: one engine `mlp`
 * per modality (one ReLU hidden layer) maps its view into a shared space, and minibatch Adam (`adam`, `valueAndGrad`,
 * `applyUpdates`) lowers CLIP's symmetric InfoNCE (`clipLoss`) of the in-batch pairs at a fixed temperature. A tower
 * can be frozen, as a pretrained anchor is in locked-image tuning and ImageBind: its parameters stay put and its
 * embeddings of the training rows are computed once.
 */
import { valueAndGrad } from 'omai-engine/autodiff'
import { clipLoss } from 'omai-engine/losses'
import { functional, mlp, type Functional, type Params } from 'omai-engine/nn'
import { adam, applyUpdates } from 'omai-engine/optim'
import { foldIn, permutation, type Key } from 'omai-engine/random'
import { div, maximum, norm, take, tensor, toArray, toFlat, type Tensor, type Value } from 'omai-engine/tensor'

/** A tower: the functional network and its current parameters. */
export interface Tower {
  readonly net: Functional
  params: Params
}

/** A tower with layer widths from input to output and parameters drawn from a key. */
export function makeTower(widths: readonly number[], key: Key): Tower {
  const net = functional(mlp(widths))
  return { net, params: net.init(key) }
}

/** Each row divided by its Euclidean length. */
export const unitRows = (z: Value): Value => div(z, maximum(norm(z, 2, 1, true), 1e-12))

/** Unit embeddings of the rows of x. */
export function embed(tower: Tower, x: readonly (readonly number[])[]): number[][] {
  return toArray(unitRows(tower.net.apply(tower.params, tensor(x as number[][])))) as number[][]
}

export interface TrainPairsOptions {
  /** Minibatch steps. */
  readonly steps: number
  /** The fixed temperature τ of the logits cos / τ. */
  readonly temperature: number
  /** Pairs per minibatch (default 32). */
  readonly batch?: number
  /** Adam's learning rate (default 0.01). */
  readonly learningRate?: number
  /** Whether each tower is trained (default both). */
  readonly trainA?: boolean
  readonly trainB?: boolean
  /** Key of the minibatch order; epoch e is shuffled by `foldIn(key, e)`. */
  readonly key: Key
  /** Called after every `every` steps and after the last one. */
  readonly every?: number
  readonly onCheckpoint?: (step: number) => void
}

/**
 * Trains towers a and b on the pairs (xa[i], xb[i]) with CLIP's loss, in place: the trained parameters are written back
 * to the towers.
 */
export function trainPairs(
  a: Tower,
  b: Tower,
  xa: readonly (readonly number[])[],
  xb: readonly (readonly number[])[],
  options: TrainPairsOptions,
): void {
  const { steps, temperature, batch = 32, learningRate = 0.01, trainA = true, trainB = true, key, every = 20 } = options
  const A = tensor(xa as number[][])
  const B = tensor(xb as number[][])
  // A frozen tower's embeddings of every training row, computed once.
  const fixedA = trainA ? null : a.net.apply(a.params, A)
  const fixedB = trainB ? null : b.net.apply(b.params, B)
  type Trainable = { a?: Params; b?: Params }
  let params: Trainable = { ...(trainA ? { a: a.params } : {}), ...(trainB ? { b: b.params } : {}) }
  const loss = (p: Trainable, rows: Tensor): Value =>
    clipLoss(
      p.a ? a.net.apply(p.a, take(A, rows, 0)) : take(fixedA as Value, rows, 0),
      p.b ? b.net.apply(p.b, take(B, rows, 0)) : take(fixedB as Value, rows, 0),
      { logitScale: 1 / temperature },
    )
  const optimizer = adam({ learningRate })
  let state = optimizer.init(params)
  const n = xa.length
  const perEpoch = Math.ceil(n / batch)
  let order: number[] = []
  for (let step = 1; step <= steps; step++) {
    const within = (step - 1) % perEpoch
    if (within === 0) order = toFlat(permutation(foldIn(key, Math.floor((step - 1) / perEpoch)), n))
    const rows = tensor(order.slice(within * batch, (within + 1) * batch), { dtype: 'int32' })
    const { grad } = valueAndGrad((p: Trainable) => loss(p, rows))(params)
    const u = optimizer.update(grad, state, params)
    state = u.state
    params = applyUpdates(params, u.updates) as Trainable
    if (params.a) a.params = params.a
    if (params.b) b.params = params.b
    if (options.onCheckpoint && (step % every === 0 || step === steps)) options.onCheckpoint(step)
  }
}
