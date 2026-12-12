/**
 * A tiny CLIP trained in the site's stage worker (Radford et al., 2021): two MLP encoders (omai `mlp`, one ReLU hidden
 * layer) map the image and caption views of `paired-shapes` into a shared 2-D space, trained by minibatch Adam
 * (`adam`, `valueAndGrad`, `applyUpdates`) on the symmetric InfoNCE of the in-batch pairs (`clipLoss`), with a
 * fixed temperature or a learned log logit scale log(1/τ) capped at log 100. Every 20 steps the run is scored on the
 * test pairs: zero-shot accuracy (each image takes the class whose caption prototype is nearest), top-1 retrieval (the
 * nearest caption describes the same class) and the embeddings of the first 10 test pairs.
 */
import { valueAndGrad } from 'omai-engine/autodiff'
import { clipLoss } from 'omai-engine/losses'
import { functional, mlp, type Params } from 'omai-engine/nn'
import { adam, applyUpdates } from 'omai-engine/optim'
import { foldIn, keyFromPath, permutation } from 'omai-engine/random'
import {
  argmax,
  div,
  exp,
  matmul,
  maximum,
  minimum,
  norm,
  take,
  tensor,
  toArray,
  toFlat,
  transpose,
  type Tensor,
  type Value,
} from 'omai-engine/tensor'
import { pairedShapes } from './paired-shapes'

export type TemperatureSetting = number | 'learned'

export type ClipInput = { temperature: TemperatureSetting; steps: number }

export type ClipCheckpoint = {
  step: number
  temperature: number
  zeroShotSeen: number
  retrievalTop1: number
  /** Unit embeddings of the first 10 test images and captions. */
  za: number[][]
  zb: number[][]
}

const HIDDEN = 32
const DIM = 2
const BATCH = 32
const EVERY = 20
const RATE = 0.01
const INITIAL_TEMPERATURE = 0.1
const MAX_SCALE = 100
const SHOWN = 10

type TwoTower = { a: Params; b: Params; logScale: Value }

const unit = (z: Value): Value => div(z, maximum(norm(z, 2, 1, true), 1e-12))

export function tinyClip(input: ClipInput, progress: (f: number) => void): ClipCheckpoint[] {
  const train = pairedShapes(keyFromPath(0, 'clip-train-data'), { n: 300, pixelNoise: 0.05 })
  const test = pairedShapes(keyFromPath(0, 'clip-test-data'), { n: 120, pixelNoise: 0.05 })
  const A = tensor(train.a)
  const B = tensor(train.b)
  const towerA = functional(mlp([train.a[0].length, HIDDEN, DIM]))
  const towerB = functional(mlp([train.b[0].length, HIDDEN, DIM]))
  const root = keyFromPath(0, 'clip-explorer')
  let params: TwoTower = {
    a: towerA.init(foldIn(root, 0)),
    b: towerB.init(foldIn(root, 1)),
    logScale: tensor([Math.log(1 / INITIAL_TEMPERATURE)]),
  }
  const scaleOf = (p: TwoTower): Value | number =>
    input.temperature === 'learned' ? exp(minimum(p.logScale, Math.log(MAX_SCALE))) : 1 / input.temperature
  const loss = (p: TwoTower, a: Value, b: Value): Value =>
    clipLoss(towerA.apply(p.a, a), towerB.apply(p.b, b), { logitScale: scaleOf(p) })
  const optimizer = adam({ learningRate: RATE })
  let state = optimizer.init(params)

  const testA = tensor(test.a)
  const testB = tensor(test.b)
  const protos = tensor(test.prototypes)
  const score = (p: TwoTower, step: number): ClipCheckpoint => {
    const za = unit(towerA.apply(p.a, testA))
    const zb = unit(towerB.apply(p.b, testB))
    const zp = unit(towerB.apply(p.b, protos))
    const cls = test.combination
    const nearestCaption = toFlat(argmax(matmul(za, transpose(zb)), 1))
    const zeroShot = toFlat(argmax(matmul(za, transpose(zp)), 1))
    const seen = cls.map((_, i) => i).filter((i) => test.heldOut[i] === 0)
    const s = scaleOf(p)
    return {
      step,
      temperature: 1 / (typeof s === 'number' ? s : toFlat(s)[0]),
      zeroShotSeen: seen.length ? seen.filter((i) => zeroShot[i] === cls[i]).length / seen.length : NaN,
      retrievalTop1: cls.filter((c, i) => cls[nearestCaption[i]] === c).length / cls.length,
      za: (toArray(za) as number[][]).slice(0, SHOWN),
      zb: (toArray(zb) as number[][]).slice(0, SHOWN),
    }
  }

  const n = train.a.length
  const perEpoch = Math.ceil(n / BATCH)
  const out: ClipCheckpoint[] = [score(params, 0)]
  let order: number[] = []
  for (let step = 1; step <= input.steps; step++) {
    const within = (step - 1) % perEpoch
    if (within === 0) order = toFlat(permutation(foldIn(root, 1000 + Math.floor((step - 1) / perEpoch)), n))
    const rows = tensor(order.slice(within * BATCH, (within + 1) * BATCH), { dtype: 'int32' })
    const a: Tensor = take(A, rows, 0)
    const b: Tensor = take(B, rows, 0)
    const { grad } = valueAndGrad((p: TwoTower) => loss(p, a, b))(params)
    const u = optimizer.update(grad, state, params)
    state = u.state
    params = applyUpdates(params, u.updates) as TwoTower
    if (step % EVERY === 0 || step === input.steps) {
      out.push(score(params, step))
      progress(step / input.steps)
    }
  }
  return out
}
