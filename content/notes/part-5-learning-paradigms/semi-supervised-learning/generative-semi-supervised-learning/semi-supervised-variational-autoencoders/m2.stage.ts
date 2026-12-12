/**
 * Kingma, Rezende, Mohamed and Welling's M2 (NeurIPS 2014, §2.2 and §3.1.2) on two-dimensional data, trained with the
 * engine's `fit` in the site's stage worker: a classifier q(y | x), an encoder q(z | x, y) and a decoder p(x | y, z),
 * multilayer perceptrons with two hidden layers of 32 units (tanh for the classifier, ReLU for the others). Each step
 * minimises (Σ_L ℒ(x, y) + (u/B) Σ_batch 𝒰(x)) / N + a · mean_L[−log q(y | x)], with ℒ the negative bound of a
 * labelled pair (Gaussian reconstruction of sd σ, closed-form KL to N(0, I), log K for the uniform label prior; one
 * reparameterised draw) and 𝒰 = Σ_y q(y | x) ℒ(x, y) − H[q(y | x)]. `mode: 'classifier'` trains the classifier alone
 * on the labelled cross-entropy, the supervised baseline.
 */
import { xy } from 'omai-engine/data'
import { fit, mlp, ModuleDict, type Params, type ReadoutScope, ReLU, Tanh } from 'omai-engine/nn'
import { adam } from 'omai-engine/optim'
import { keyFromPath, normal } from 'omai-engine/random'
import {
  add,
  concat,
  exp,
  item,
  logSoftmax,
  mean,
  mul,
  neg,
  oneHot,
  reshape,
  softmax,
  square,
  sub,
  sum,
  take,
  tensor,
  toArray,
  toFlat,
  type Value,
} from 'omai-engine/tensor'

const K = 2
const LATENT = 1
const SD = 0.1
const BATCH = 64

/** What one run needs: the split data, the mode and the training, and what each checkpoint evaluates. */
export interface M2Input {
  readonly labelledX: number[][]
  readonly labelledY: number[]
  readonly unlabelledX: number[][]
  /** The true classes of the unlabelled points, for the accuracy. */
  readonly truth: number[]
  readonly mode: 'm2' | 'classifier'
  readonly classWeight: number
  readonly steps: number
  readonly rate: number
  readonly seed: number
  /** Points whose q(class 1 | x) each checkpoint holds. */
  readonly grid: number[][]
  /** Codes z that each checkpoint decodes for both classes. */
  readonly codes: number[]
  readonly every: number
}

/** One checkpoint, plain arrays only. */
export interface M2Checkpoint {
  readonly step: number
  readonly accuracy: number
  /** Mean ℒ over the labelled points and mean 𝒰 over the unlabelled points (fixed draws). */
  readonly labelled: number
  readonly unlabelled: number
  readonly ce: number
  /** q(class 1 | x) on the grid. */
  readonly grid: number[]
  /** The decoder's means at the codes, one array of [x₁, x₂] per class. */
  readonly decoded: number[][][]
}

/** Trains M2 (or the classifier alone) and returns a checkpoint at step 0, every `every` steps and at the end. */
export function trainM2(input: M2Input, progress: (fraction: number) => void): M2Checkpoint[] {
  const d = input.labelledX[0]?.length ?? 2
  const key = (...path: (string | number)[]) => keyFromPath(0, input.seed, 'm2', ...path)
  const net = new ModuleDict({
    encoder: mlp([d + K, 32, 32, 2 * LATENT], { activation: () => new ReLU(), key: key('encoder') }),
    decoder: mlp([LATENT + K, 32, 32, d], { activation: () => new ReLU(), key: key('decoder') }),
    classifier: mlp([d, 32, 32, K], { activation: () => new Tanh(), key: key('classifier') }),
  })
  const enc = net.get('encoder')
  const dec = net.get('decoder')
  const cls = net.get('classifier')
  const xl = tensor(input.labelledX)
  const yl = tensor(input.labelledY, { dtype: 'int32' })
  const ylHot = oneHot(yl, K)
  const xuAll = tensor(input.unlabelledX)
  const u = input.unlabelledX.length
  const N = input.labelledX.length + u
  const B = Math.min(BATCH, u)
  const logNorm = d * Math.log(SD * Math.sqrt(2 * Math.PI))
  /** ℒ(x, y) per row, one reparameterised draw `eps` [n, L]. */
  const bound = (p: Params, x: Value, labels: Value, eps: Value): Value => {
    const h = enc.apply(p['encoder'] as Params, concat([x, labels], 1))
    const mu = take(h, tensor([0], { dtype: 'int32' }), 1)
    const logVar = take(h, tensor([1], { dtype: 'int32' }), 1)
    const z = add(mu, mul(exp(mul(logVar, 0.5)), eps))
    const xHat = dec.apply(p['decoder'] as Params, concat([z, labels], 1))
    const nll = add(mul(sum(square(sub(x, xHat)), 1), 1 / (2 * SD * SD)), logNorm)
    const kl = mul(sum(sub(add(square(mu), exp(logVar)), add(logVar, 1)), 1), 0.5)
    return add(add(nll, kl), Math.log(K))
  }
  /** 𝒰(x) per row: Σ_y q_y ℒ(x, y) − H[q]. */
  const unlabelledBound = (p: Params, x: Value, epsKey: (k: number) => Value): Value => {
    const n = x.shape[0] ?? 0
    const logQ = logSoftmax(cls.apply(p['classifier'] as Params, x), -1)
    const q = exp(logQ)
    const parts = Array.from({ length: K }, (_, k) => {
      const labels = oneHot(tensor(new Array<number>(n).fill(k), { dtype: 'int32' }), K)
      const at = tensor([k], { dtype: 'int32' })
      // Column k of q times (ℒ(x, k) + log q_k), all [n, 1].
      return mul(take(q, at, 1), add(reshape(bound(p, x, labels, epsKey(k)), [n, 1]), take(logQ, at, 1)))
    })
    return sum(concat(parts, 1), 1)
  }
  const crossEntropy = (p: Params, x: Value, y: Value): Value =>
    neg(mean(sum(mul(logSoftmax(cls.apply(p['classifier'] as Params, x), -1), y), 1)))

  // Fixed draws for the readouts' bounds, so checkpoints compare like with like.
  const fixedL = normal(key('readout', 'labelled'), [input.labelledX.length, LATENT])
  const fixedU = Array.from({ length: K }, (_, k) => normal(key('readout', 'unlabelled', k), [u, LATENT]))
  const gridX = tensor(input.grid)
  const codes = tensor(input.codes.map((c) => [c]))
  const checkpoints: M2Checkpoint[] = []
  const read = (p: Params, scope: ReadoutScope) => {
    const step = scope.step
    const qU = toFlat(softmax(cls.apply(p['classifier'] as Params, xuAll), -1))
    let right = 0
    input.truth.forEach((c, i) => {
      if ((qU[2 * i + 1] > 0.5 ? 1 : 0) === c) right++
    })
    const qG = toFlat(softmax(cls.apply(p['classifier'] as Params, gridX), -1))
    checkpoints.push({
      step,
      accuracy: right / input.truth.length,
      labelled: item(mean(bound(p, xl, ylHot, fixedL))),
      unlabelled: item(mean(unlabelledBound(p, xuAll, (k) => fixedU[k]))),
      ce: item(crossEntropy(p, xl, ylHot)),
      grid: qG.filter((_, i) => i % 2 === 1),
      decoded:
        input.codes.length === 0
          ? []
          : Array.from({ length: K }, (_, k) => {
              const labels = oneHot(tensor(new Array<number>(input.codes.length).fill(k), { dtype: 'int32' }), K)
              return toArray(dec.apply(p['decoder'] as Params, concat([codes, labels], 1))) as number[][]
            }),
    })
    progress(step / input.steps)
    return step
  }
  fit(net, xy(input.unlabelledX, new Array<number>(u).fill(0)), {
    objective: (p, batch, scope) => {
      const ce = crossEntropy(p, xl, ylHot)
      if (input.mode === 'classifier') return ce
      const xb = batch.x as Value
      const lb = sum(
        bound(
          p,
          xl,
          ylHot,
          normal(keyFromPath(0, input.seed, 'eps', scope.step, 'l'), [input.labelledX.length, LATENT]),
        ),
      )
      const nb = xb.shape[0] ?? B
      const ub = sum(
        unlabelledBound(p, xb, (k) => normal(keyFromPath(0, input.seed, 'eps', scope.step, k), [nb, LATENT])),
      )
      return add(mul(add(lb, mul(ub, u / nb)), 1 / N), mul(ce, input.classWeight))
    },
    phases: [{ optimizer: adam({ learningRate: input.rate }), steps: input.steps }],
    batchSize: B,
    key: key('fit'),
    readouts: { checkpoint: { every: input.every, read } },
  })
  return checkpoints
}
