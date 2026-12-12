/**
 * A toy joint-embedding run for the dimensional-collapse figure, composed from engine calls. The data are standard
 * Gaussian points in eight dimensions; each view adds Gaussian noise whose standard deviation grows across the
 * coordinates, from 0.2 on the first to 1.6 on the last, so the augmentation is weak along some directions and stronger
 * than the data (standard deviation 1) along the last three. A linear encoder (`Linear`, eight outputs) is trained with `fit` (Adam) on one of four
 * objectives from `omai-engine/losses`: the invariance term alone, invariance with VICReg's variance hinge, the full
 * VICReg loss, or InfoNCE. Every few steps the run records the singular values of the centred embeddings of the clean
 * points (`svdvals`) and their effective rank (`effectiveRank`).
 */
import { xy } from 'omai-engine/data'
import { infoNce, vicreg } from 'omai-engine/losses'
import { type Callback, type FitObjective, fit, functional, Linear, type Params, Sequential } from 'omai-engine/nn'
import { adam } from 'omai-engine/optim'
import { effectiveRank } from 'omai-engine/learn'
import { svdvals } from 'omai-engine/numerics/linalg'
import { foldIn, keyFromPath, normal } from 'omai-engine/random'
import { add, mul, tensor, toArray, toFlat, type Value } from 'omai-engine/tensor'

/** The input and embedding dimension. */
export const DIM = 8
/** The augmentation noise standard deviation on each input coordinate. */
export const NOISE = Array.from({ length: DIM }, (_, i) => 0.2 * (i + 1))
const POINTS = 512
const BATCH = 128
const EVERY = 5

/** The objectives the figure compares. */
export type CollapseLoss = 'invariance' | 'variance' | 'vicreg' | 'infonce'

/** The input of {@link collapseRun}. */
export interface CollapseInput {
  readonly loss: CollapseLoss
  readonly steps: number
  readonly learningRate: number
  /** InfoNCE temperature. */
  readonly temperature: number
  readonly seed: number
}

/** One recorded step: singular values of the centred clean embeddings (largest first) and their effective rank. */
export interface CollapseCheckpoint {
  readonly step: number
  readonly singular: number[]
  readonly effectiveRank: number
}

export interface CollapseResult {
  readonly input: CollapseInput
  readonly checkpoints: CollapseCheckpoint[]
}

/** Singular values of the centred embeddings divided by sqrt(n), so they are the standard deviations along the principal axes. */
function spectrum(z: number[][]): CollapseCheckpoint['singular'] {
  const n = z.length
  const mean = z[0].map((_, j) => z.reduce((s, r) => s + r[j], 0) / n)
  const centred = z.map((r) => r.map((v, j) => v - mean[j]))
  return toFlat(svdvals(tensor(centred))).map((s) => s / Math.sqrt(n))
}

/**
 * The effective rank of the centred embeddings, or 0 once their total variance has fallen below a millionth of the
 * reference (the variance at step 0). Effective rank ignores scale, so without the floor a complete collapse would
 * still report the rank of its vanishing noise.
 */
function rankOf(z: number[][], reference: number): number {
  const n = z.length
  const mean = z[0].map((_, j) => z.reduce((s, r) => s + r[j], 0) / n)
  const centred = z.map((r) => r.map((v, j) => v - mean[j]))
  const total = centred.reduce((s, r) => s + r.reduce((a, v) => a + v * v, 0), 0) / n
  return total > 1e-6 * reference ? effectiveRank(centred) : 0
}

/** Train the linear encoder on one objective and record the spectrum (a fraction of a second at 400 steps). */
export function collapseRun(input: CollapseInput, progress: (fraction: number) => void = () => {}): CollapseResult {
  const root = keyFromPath(input.seed, 21)
  const x = toArray(normal(foldIn(root, 0), [POINTS, DIM])) as number[][]
  const model = new Sequential(new Linear(DIM, DIM, { bias: false }))
  const net = functional(model)
  model.setParams(net.init(foldIn(root, 1)))
  const noise = tensor([NOISE])
  const view = (batch: Value, key: ReturnType<typeof foldIn>): Value =>
    add(batch, mul(normal(key, [batch.shape[0] ?? 0, DIM]), noise))
  const objective: FitObjective = (params, batch, scope) => {
    const za = net.apply(params, view(batch.x, foldIn(scope.key, 0)))
    const zb = net.apply(params, view(batch.x, foldIn(scope.key, 1)))
    switch (input.loss) {
      case 'invariance':
        return vicreg(za, zb, { variance: 0, covariance: 0 })
      case 'variance':
        return vicreg(za, zb, { covariance: 0 })
      case 'vicreg':
        return vicreg(za, zb)
      case 'infonce':
        return infoNce(za, zb, { temperature: input.temperature })
    }
  }
  const all = tensor(x)
  const checkpoints: CollapseCheckpoint[] = []
  let reference = 0
  const record = (step: number, params: Params) => {
    const z = toArray(net.apply(params, all)) as number[][]
    const singular = spectrum(z)
    if (step === 0) reference = singular.reduce((s, v) => s + v * v, 0)
    checkpoints.push({ step, singular, effectiveRank: rankOf(z, reference) })
  }
  const start = net.init(foldIn(root, 1))
  record(0, start)
  const perEpoch = Math.ceil(POINTS / BATCH)
  const recorder: Callback = {
    name: 'spectrum',
    onBatchEnd: (ctx) => {
      if (ctx.step % EVERY === 0 && ctx.step <= input.steps) {
        record(ctx.step, ctx.params)
        progress(ctx.step / input.steps)
      }
    },
  }
  fit(
    model,
    xy(
      x,
      x.map(() => [0]),
    ),
    {
      objective,
      optimizer: adam({ learningRate: input.learningRate }),
      epochs: Math.max(1, Math.ceil(input.steps / perEpoch)),
      batchSize: BATCH,
      key: foldIn(root, 2),
      callbacks: [recorder],
    },
  )
  return { input, checkpoints }
}
