/**
 * Test-time adaptation on the engine's 8 by 8 handwritten digits, composed from engine calls. It serves the figure of
 * `test-time-adaptation` (through `test-time-adaptation/tta.stage.ts`), and `runStream` and `corrupt` stand in for a
 * missing engine `testTimeAdapt` and image-corruption modifier (OMAI_ENGINE_GAPS.md, online-transfer-learning-1).
 *
 * The source model is a 64-32-32-10 network with batch normalisation after each hidden linear layer (engine
 * `Sequential` of `Linear`, `BatchNorm1d` and `ReLU`), trained by the engine `fit` with Adam on the cross-entropy
 * of clean digits (grey levels scaled to [0, 1]). The test digits are then corrupted at a severity s in [0, 5]:
 *
 * - `contrast`: x' = (1 - 0.16 s) x + 0.12 s, lower contrast and higher brightness, the same affine map on every pixel;
 * - `noise`: x' = x + 0.12 s e with e standard normal per pixel (engine `normal`);
 * - `blur`: x' = (1 - s / 5) x + (s / 5) B x, with B the 3 by 3 box blur of the 8 by 8 image (engine `blur`).
 *
 * The test stream is cut into batches in a seeded order (or sorted by class, a stream whose batches each hold one or two
 * digits) and each method predicts each batch once:
 *
 * - `source`: evaluation mode, the running statistics from training;
 * - `bn`: training mode, each batch normalised with its own statistics (prediction-time batch normalisation);
 * - `tent`: batch statistics as `bn`, and after predicting a batch one Adam step (engine `adam`, `valueAndGrad`) on
 *   the scale and shift of both normalisation layers, minimising the mean entropy (engine `entropy`) of the batch's
 *   predicted class probabilities. All other weights stay as trained. The adapted parameters carry over to the next
 *   batch, and to the next pass over the stream.
 */
import { valueAndGrad } from 'omai-engine/autodiff'
import { xy } from 'omai-engine/data'
import { digits } from 'omai-engine/datasets'
import { entropy } from 'omai-engine/information'
import { crossEntropy } from 'omai-engine/losses'
import { BatchNorm1d, fit, Linear, type Params, ReLU, Sequential } from 'omai-engine/nn'
import { adam, applyUpdates } from 'omai-engine/optim'
import { foldIn, keyFromPath, normal, permutation } from 'omai-engine/random'
import { argmax, mean, softmax, tensor, toArray, toFlat, type Value } from 'omai-engine/tensor'
import { blur } from 'omai-engine/vision'

export type Shift = 'contrast' | 'noise' | 'blur'

export const SHIFTS: { value: Shift; label: string }[] = [
  { value: 'contrast', label: 'contrast and brightness' },
  { value: 'noise', label: 'Gaussian noise' },
  { value: 'blur', label: 'blur' },
]

/** Hidden width of the source network. */
export const WIDTH = 32
/** Share of the digits held out as the test stream. */
const TEST_SHARE = 0.3
/** Epochs and minibatch size of source training. */
const EPOCHS = 30
const TRAIN_BATCH = 64
/** The normalisation layers of the Sequential, by index. */
const NORM_LAYERS = ['1', '4'] as const

/** The digits with grey levels in [0, 1], split into training rows and a test stream by a seeded permutation. */
function splitDigits(seed: number) {
  const d = digits()
  const x = (toArray(d.x) as number[][]).map((r) => r.map((v) => v / 16))
  const y = Array.from(toFlat(d.y), Number)
  const order = Array.from(toFlat(permutation(keyFromPath(seed, 0), x.length)), Number)
  const nTest = Math.round(TEST_SHARE * x.length)
  const pick = (rows: number[]) => ({ x: rows.map((i) => x[i] ?? []), y: rows.map((i) => y[i] ?? 0) })
  return { train: pick(order.slice(nTest)), test: pick(order.slice(0, nTest)) }
}

/** A trained source network and its data, kept per seed (training takes about a second). */
interface Source {
  readonly model: Sequential
  readonly test: { x: number[][]; y: number[] }
  readonly trainAccuracy: number
}

const sources = new Map<number, Source>()

/** Train (or recall) the source network of a seed. */
export function sourceModel(seed: number): Source {
  const kept = sources.get(seed)
  if (kept) return kept
  const root = keyFromPath(seed, 1)
  const { train, test } = splitDigits(seed)
  const model = new Sequential(
    new Linear(64, WIDTH, { key: foldIn(root, 0) }),
    new BatchNorm1d(WIDTH),
    new ReLU(),
    new Linear(WIDTH, WIDTH, { key: foldIn(root, 1) }),
    new BatchNorm1d(WIDTH),
    new ReLU(),
    new Linear(WIDTH, 10, { key: foldIn(root, 2) }),
  )
  fit(model, xy(train.x, train.y), {
    loss: crossEntropy,
    optimizer: adam({ learningRate: 0.01 }),
    epochs: EPOCHS,
    batchSize: TRAIN_BATCH,
    key: foldIn(root, 3),
  })
  model.eval()
  const predicted = Array.from(toFlat(argmax(model.forward(tensor(train.x)) as Value, -1)), Number)
  const trainAccuracy = predicted.filter((c, i) => c === train.y[i]).length / train.y.length
  const source = { model, test, trainAccuracy }
  sources.set(seed, source)
  return source
}

/** The 3 by 3 box blur of an 8 by 8 image stored row by row (engine `blur`, OpenCV's reflect-101 border). */
const boxBlur = (row: readonly number[]): number[] =>
  Array.from(toFlat(blur(tensor(Array.from({ length: 8 }, (_, r) => row.slice(8 * r, 8 * r + 8))), [3, 3])), Number)

/** The test inputs corrupted by one shift at severity s in [0, 5]. */
export function corrupt(x: number[][], shift: Shift, severity: number, seed: number): number[][] {
  if (shift === 'contrast') {
    const a = 1 - 0.16 * severity
    const b = 0.12 * severity
    return x.map((r) => r.map((v) => a * v + b))
  }
  if (shift === 'noise') {
    const e = toArray(normal(keyFromPath(seed, 2), [x.length, 64])) as number[][]
    return x.map((r, i) => r.map((v, j) => v + 0.12 * severity * (e[i]?.[j] ?? 0)))
  }
  const w = severity / 5
  return x.map((r) => {
    const blurred = boxBlur(r)
    return r.map((v, j) => (1 - w) * v + w * (blurred[j] ?? 0))
  })
}

/** What one adaptation run needs. */
export interface TtaSettings {
  readonly shift: Shift
  readonly batchSize: number
  /** Adam learning rate of Tent. */
  readonly rate: number
  /** Passes of Tent over the test stream. */
  readonly passes: number
  /** The order of the stream: shuffled, or sorted by class so that each batch holds one or two digits. */
  readonly order: StreamOrder
  readonly seed: number
}

export type StreamOrder = 'shuffled' | 'sorted'

/** Per-batch record of one method over the stream. */
export interface StreamTrace {
  /** Accuracy on each batch, in stream order (all passes). */
  readonly batchAccuracy: number[]
  /** Mean prediction entropy (nats) on each batch. */
  readonly batchEntropy: number[]
  /** Accuracy over the last pass. */
  readonly accuracy: number
  /** Share of the last pass's predictions that fall on the most predicted class. */
  readonly topClassShare: number
}

type Mode = 'source' | 'bn' | 'tent'

/** Run one method over the corrupted stream. */
export function runStream(source: Source, x: number[][], mode: Mode, s: TtaSettings): StreamTrace {
  const { model } = source
  const y = source.test.y
  const n = x.length
  const shuffled = Array.from(toFlat(permutation(keyFromPath(s.seed, 3), n)), Number)
  const order = s.order === 'sorted' ? [...shuffled].sort((a, b) => (y[a] ?? 0) - (y[b] ?? 0)) : shuffled
  const size = Math.max(2, Math.round(s.batchSize))
  const all = model.params as Record<string, Params>
  type Norm = Record<string, Params>
  let norm: Norm = Object.fromEntries(NORM_LAYERS.map((k) => [k, all[k] as Params]))
  const optimiser = adam({ learningRate: s.rate })
  let state = optimiser.init(norm)
  const logitsOf = (p: Norm, xb: Value): Value =>
    mode === 'source'
      ? (model.apply({ ...all, ...p }, xb, { train: false }) as Value)
      : (model.apply({ ...all, ...p }, xb, { train: true, buffers: model.buffers }) as Value)
  const objective = (xb: Value) => (p: Norm) => mean(entropy(softmax(logitsOf(p, xb), -1)))
  // Every method makes the same passes, so the traces line up; only Tent's predictions change between passes.
  const passes = Math.max(1, Math.round(s.passes))
  const batchAccuracy: number[] = []
  const batchEntropy: number[] = []
  let lastPass: number[] = []
  for (let pass = 0; pass < passes; pass++) {
    const predicted = new Array<number>(n).fill(-1)
    for (let start = 0; start < n; start += size) {
      const rows = order.slice(start, start + size)
      if (rows.length < 2) continue
      const xb = tensor(rows.map((i) => x[i] ?? []))
      let logits: Value
      if (mode === 'tent') {
        // Tent predicts the batch with the current parameters, then takes one step on its entropy.
        const { value, grad } = valueAndGrad(objective(xb))(norm)
        logits = logitsOf(norm, xb)
        batchEntropy.push(Number(toFlat(value)[0]))
        const u = optimiser.update(grad, state, norm)
        state = u.state
        norm = applyUpdates(norm, u.updates) as Norm
      } else {
        logits = logitsOf(norm, xb)
        batchEntropy.push(Number(toFlat(mean(entropy(softmax(logits, -1))))[0]))
      }
      const out = Array.from(toFlat(argmax(logits, -1)), Number)
      rows.forEach((row, k) => (predicted[row] = out[k] ?? -1))
      batchAccuracy.push(out.filter((c, k) => c === y[rows[k] ?? 0]).length / rows.length)
    }
    lastPass = predicted
  }
  const scored = lastPass.flatMap((c, i) => (c < 0 ? [] : [[c, y[i] ?? 0]]))
  const counts = new Array<number>(10).fill(0)
  for (const [c] of scored) counts[c ?? 0] = (counts[c ?? 0] ?? 0) + 1
  return {
    batchAccuracy,
    batchEntropy,
    accuracy: scored.filter(([c, t]) => c === t).length / Math.max(1, scored.length),
    topClassShare: Math.max(...counts) / Math.max(1, scored.length),
  }
}

/** The three methods on one corrupted stream. */
export interface SeverityRun {
  readonly source: StreamTrace
  readonly bn: StreamTrace
  readonly tent: StreamTrace
}

/** The study the figure shows: the three methods' runs at every severity of one shift. */
export interface TtaStudy {
  readonly severities: number[]
  readonly runs: SeverityRun[]
  /** Accuracy of the source network on its own training rows, and the number of test rows. */
  readonly trainAccuracy: number
  readonly testSize: number
}

/** Severities of the study, 0 (clean) to 5. */
export const SEVERITIES = [0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5]

/** Train (or recall) the source network and run the three methods at every severity. */
export function ttaStudy(input: TtaSettings, progress: (fraction: number) => void = () => {}): TtaStudy {
  const source = sourceModel(input.seed)
  progress(0.3)
  const runs = SEVERITIES.map((severity, i) => {
    const x = corrupt(source.test.x, input.shift, severity, input.seed)
    const run = {
      source: runStream(source, x, 'source', input),
      bn: runStream(source, x, 'bn', input),
      tent: runStream(source, x, 'tent', input),
    }
    progress(0.3 + (0.7 * (i + 1)) / SEVERITIES.length)
    return run
  })
  return { severities: SEVERITIES, runs, trainAccuracy: source.trainAccuracy, testSize: source.test.y.length }
}
