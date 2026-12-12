/**
 * A toy DINO run (Caron et al., 2021) for the self-distillation figure, composed from engine calls. Four Gaussian
 * blobs in the plane (`makeBlobs`) are the data. The student is an MLP (`mlp`, two hidden ReLU layers of 32) with K
 * outputs; the teacher has the same architecture and follows the student as an exponential moving average
 * (`incrementalUpdate`). `fit` (Adam) trains the student on DINO's `selfDistillationLoss`: the cross-entropy from the
 * teacher's centred, sharpened softmax on one jittered view to the student's softmax on the other view, with the two
 * views as multi-crop pairs. The centre is the engine's `updateCentre` moving average of the teacher's batch-mean
 * output, updated with the teacher after each step in a training callback. Every few steps the run records the collapse diagnostics of the DINO paper on the
 * clean points: the mean entropy of the teacher's output, the entropy of its mean over the data and the KL divergence
 * from the teacher's output to the student's.
 */
import { xyClasses } from 'omai-engine/data'
import { makeBlobs } from 'omai-engine/datasets'
import { selfDistillationLoss, updateCentre } from 'omai-engine/losses'
import { type Callback, type FitObjective, fit, functional, mlp, type Params } from 'omai-engine/nn'
import { adam, incrementalUpdate } from 'omai-engine/optim'
import { foldIn, keyFromPath, normal } from 'omai-engine/random'
import { add, div, logSoftmax, mul, softmax, stack, sub, tensor, toArray, toFlat, type Value } from 'omai-engine/tensor'

/** The number of outputs (prototypes) of the student and teacher. */
export const PROTOTYPES = 8
/** The four blob centres. */
export const CENTRES = [
  [1, 1],
  [5, 1],
  [1, 5],
  [5, 5],
]
const POINTS = 256
const SPREAD = 0.45
/** The standard deviation of the Gaussian jitter that makes each view. */
export const JITTER = 0.4
const BATCH = 64
const HIDDEN = 32
/** The student temperature of the DINO paper. */
export const STUDENT_TEMPERATURE = 0.1
const CENTRE_MOMENTUM = 0.9
const EVERY = 10

/** The input of {@link dinoRun}. */
export interface DinoInput {
  readonly centring: boolean
  /** The teacher temperature; the student's is 0.1, so a teacher temperature below 0.1 sharpens. */
  readonly teacherTemperature: number
  /** The teacher's moving-average rate lambda in [0, 1). */
  readonly momentum: number
  readonly steps: number
  readonly learningRate: number
  readonly seed: number
}

/** The collapse diagnostics at one step, in nats. */
export interface DinoCheckpoint {
  readonly step: number
  /** The teacher's output entropy averaged over points: log K for a uniform output, 0 for a one-hot one. */
  readonly entropy: number
  /** The entropy of the teacher's output averaged over points: 0 when every point picks the same prototype. */
  readonly entropyOfMean: number
  /** KL(teacher || student) averaged over points: 0 when the student matches the teacher, as at collapse. */
  readonly kl: number
}

/** A finished run: the diagnostics over training, and the data with each point's prototype under the final teacher. */
export interface DinoResult {
  readonly input: DinoInput
  readonly checkpoints: readonly DinoCheckpoint[]
  readonly x: readonly (readonly number[])[]
  readonly blob: readonly number[]
  /** The prototype each point picks (the teacher's largest output). */
  readonly prototype: readonly number[]
  /** The largest teacher probability of each point. */
  readonly confidence: readonly number[]
  /** The number of prototypes that at least 2% of the points pick. */
  readonly used: number
}

/** Entropy in nats of each row of a matrix of probabilities. */
function rowEntropies(p: readonly (readonly number[])[]): number[] {
  return p.map((row) => -row.reduce((s, q) => (q > 0 ? s + q * Math.log(q) : s), 0))
}

/** Run DINO on the toy for the given settings (under a second at 400 steps). */
export function dinoRun(input: DinoInput, progress: (fraction: number) => void = () => {}): DinoResult {
  const root = keyFromPath(input.seed, 7)
  const data = makeBlobs(foldIn(root, 0), { centers: CENTRES, counts: CENTRES.map(() => POINTS / 4), sd: SPREAD }).data
  const x = toArray(data.x) as number[][]
  const blob = toFlat(data.y)
  const model = mlp([2, HIDDEN, HIDDEN, PROTOTYPES])
  const net = functional(model)
  const start = net.init(foldIn(root, 1))
  model.setParams(start)
  let teacher: Params = start
  let centre: Value = tensor(new Array<number>(PROTOTYPES).fill(0))
  let lastTeacher: Value | undefined
  const tauT = input.teacherTemperature
  const centred = (logits: Value): Value => (input.centring ? sub(logits, centre) : logits)
  const teacherProbs = (logits: Value): Value => softmax(div(centred(logits), tauT), -1)

  const all = tensor(x)
  const checkpoints: DinoCheckpoint[] = []
  const record = (step: number, student: Params) => {
    const pt = toArray(teacherProbs(net.apply(teacher, all))) as number[][]
    const logPs = toArray(logSoftmax(div(net.apply(student, all), STUDENT_TEMPERATURE), -1)) as number[][]
    const h = rowEntropies(pt)
    const avg = pt[0].map((_, k) => pt.reduce((s, r) => s + r[k], 0) / pt.length)
    const kl = pt.map((r, i) => r.reduce((s, q, k) => (q > 0 ? s + q * (Math.log(q) - logPs[i][k]) : s), 0))
    checkpoints.push({
      step,
      entropy: h.reduce((a, b) => a + b, 0) / h.length,
      entropyOfMean: rowEntropies([avg])[0],
      kl: kl.reduce((a, b) => a + b, 0) / kl.length,
    })
  }
  record(0, start)

  // The student loss: the teacher's distribution on each view is the target for the student on the other view.
  const objective: FitObjective = (params, batch, scope) => {
    const n = batch.x.shape[0] ?? 0
    const a = add(batch.x, mul(normal(foldIn(scope.key, 0), [n, 2]), JITTER))
    const b = add(batch.x, mul(normal(foldIn(scope.key, 1), [n, 2]), JITTER))
    const teacherLogits = stack([net.apply(teacher, a), net.apply(teacher, b)])
    lastTeacher = teacherLogits
    return selfDistillationLoss(stack([net.apply(params, a), net.apply(params, b)]), teacherLogits, {
      studentTemperature: STUDENT_TEMPERATURE,
      teacherTemperature: tauT,
      centre: input.centring ? centre : undefined,
      multiCrop: true,
    })
  }
  // After each update: the teacher moves towards the student, the centre towards the teacher's batch mean.
  const teacherUpdate: Callback = {
    name: 'dino-teacher',
    onBatchEnd: (ctx) => {
      teacher = incrementalUpdate(ctx.params, teacher, 1 - input.momentum) as Params
      if (lastTeacher !== undefined) centre = updateCentre(centre, lastTeacher, CENTRE_MOMENTUM)
      if (ctx.step % EVERY === 0) {
        record(ctx.step, ctx.params)
        progress(ctx.step / input.steps)
      }
    },
  }
  const perEpoch = Math.ceil(POINTS / BATCH)
  fit(model, xyClasses(x, blob), {
    objective,
    optimizer: adam({ learningRate: input.learningRate }),
    epochs: Math.max(1, Math.ceil(input.steps / perEpoch)),
    batchSize: BATCH,
    key: foldIn(root, 2),
    callbacks: [teacherUpdate],
  })
  const final = toArray(teacherProbs(net.apply(teacher, all))) as number[][]
  const prototype = final.map((r) => r.indexOf(Math.max(...r)))
  const confidence = final.map((r) => Math.max(...r))
  const counts = new Array(PROTOTYPES).fill(0)
  for (const k of prototype) counts[k]++
  return {
    input,
    checkpoints,
    x,
    blob,
    prototype,
    confidence,
    used: counts.filter((c) => c >= 0.02 * POINTS).length,
  }
}
