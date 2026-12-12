/**
 * A joint-embedding training run with label-free geometry measures, for the effective-rank-and-representation-geometry
 * figure, composed from omai-engine calls. Gaussian points in eight dimensions carry four classes on coordinates 4 and 5
 * (means at the corners of a square of side 3); each view adds noise whose standard deviation grows from 0.2 on the
 * first coordinate to 1.6 on the last. A linear encoder with a bias (`Linear`, eight outputs) is trained with `fit`
 * (Adam) on one of four objectives from `omai-engine/losses`. Every few steps the run records, on all the points:
 * RankMe (`learn.effectiveRank` of the raw embeddings), the effective rank of the centred embeddings (0 once their
 * variance falls below a millionth of its starting value), `learn.alignment` of two fixed views, `learn.uniformity`,
 * `learn.anisotropy` (the mean cosine similarity over all pairs) and the held-out accuracy of a softmax probe for the
 * four classes (`explain.trainProbe`).
 */
import { xy } from 'omai-engine/data'
import { trainProbe } from 'omai-engine/explain'
import { alignment, anisotropy, effectiveRank, uniformity } from 'omai-engine/learn'
import { infoNce, vicreg } from 'omai-engine/losses'
import { type Callback, type FitObjective, fit, functional, Linear, type Params, Sequential } from 'omai-engine/nn'
import { adam } from 'omai-engine/optim'
import { foldIn, keyFromPath, normal } from 'omai-engine/random'
import { add, mean, mul, square, sub, sum, tensor, toArray, toFlat, type Value } from 'omai-engine/tensor'
import { splitRows } from './probes'

const DIM = 8
const NOISE = Array.from({ length: DIM }, (_, i) => 0.2 * (i + 1))
const POINTS = 512
const BATCH = 128
const EVERY = 10
const CLASSES = 4
const MEANS = [
  [1.5, 1.5],
  [1.5, -1.5],
  [-1.5, 1.5],
  [-1.5, -1.5],
]

/** The objectives the figure compares. */
export type GeometryLoss = 'infonce' | 'vicreg' | 'variance' | 'invariance'

/** The input of {@link geometryRun}. */
export interface GeometryInput {
  readonly loss: GeometryLoss
  readonly steps: number
  readonly learningRate: number
  /** InfoNCE temperature. */
  readonly temperature: number
  readonly seed: number
}

/** The measures at one recorded step. */
export interface GeometryCheckpoint {
  readonly step: number
  /** Effective rank of the raw embeddings, as RankMe computes it. */
  readonly rankMe: number
  /** Effective rank of the centred embeddings, 0 once their variance has collapsed. */
  readonly centredRank: number
  readonly alignment: number
  readonly uniformity: number
  /** Mean cosine similarity between the embeddings of different points. */
  readonly anisotropy: number
  /** Held-out accuracy of a linear probe for the four classes. */
  readonly probe: number
}

export interface GeometryResult {
  readonly input: GeometryInput
  readonly checkpoints: GeometryCheckpoint[]
}

/** The total variance of the rows: the trace of their covariance, about the column means. */
function totalVariance(z: Value): number {
  return (toFlat(sum(square(sub(z, mean(z, 0, true)))))[0] ?? 0) / (z.shape[0] ?? 1)
}

/** Train the encoder on one objective and record the geometry (about a second at 400 steps). */
export function geometryRun(input: GeometryInput, progress: (fraction: number) => void = () => {}): GeometryResult {
  const root = keyFromPath(input.seed, 31)
  const raw = toArray(normal(foldIn(root, 0), [POINTS, DIM])) as number[][]
  const labels = raw.map((_, i) => i % CLASSES)
  const x = raw.map((r, i) => r.map((v, j) => v + (j === 3 ? MEANS[labels[i]][0] : j === 4 ? MEANS[labels[i]][1] : 0)))
  const model = new Sequential(new Linear(DIM, DIM))
  const net = functional(model)
  const start = net.init(keyFromPath(input.seed, 32))
  model.setParams(start)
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
  const viewA = view(all, foldIn(root, 5))
  const viewB = view(all, foldIn(root, 6))
  const split = splitRows(POINTS, keyFromPath(input.seed, 40))
  const testLabels = split.test.map((i) => labels[i])
  const checkpoints: GeometryCheckpoint[] = []
  let floor = 0
  const record = (step: number, params: Params) => {
    const zt = net.apply(params, all)
    if (step === 0) floor = 1e-6 * totalVariance(zt)
    const z = toArray(zt) as number[][]
    const za = toArray(net.apply(params, viewA)) as number[][]
    const zb = toArray(net.apply(params, viewB)) as number[][]
    const probe = trainProbe(
      z,
      labels,
      { classes: CLASSES, alpha: 1e-3, maxIter: 50, key: keyFromPath(input.seed, 41) },
      split.train,
    ).accuracy(
      split.test.map((i) => z[i]),
      testLabels,
    )
    checkpoints.push({
      step,
      rankMe: effectiveRank(z),
      centredRank: effectiveRank(z, { centre: true, varianceFloor: floor }),
      alignment: alignment(za, zb),
      uniformity: uniformity(z),
      anisotropy: anisotropy(z),
      probe,
    })
  }
  record(0, start)
  const perEpoch = Math.ceil(POINTS / BATCH)
  const recorder: Callback = {
    name: 'geometry',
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
