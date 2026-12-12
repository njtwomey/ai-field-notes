/**
 * A two-domain toy for adapting a pretrained encoder, composed from engine calls. It serves the figures of
 * `transfer-learning-and-fine-tuning` (FrozenOrFineTuned) and
 * `robustness-and-calibration-of-pretrained-representations` (ShiftedAccuracy).
 *
 * Inputs are vectors in R^40. A random rotation (engine `orthogonal`) fixes orthonormal directions u_0, ..., u_39.
 * The source domain has standard Gaussian inputs and four binary source tasks, y_j = 1[u_j . x > 0] for j = 0, ..., 3.
 * Pretraining fits a two-layer linear network (an encoder Linear(40, 4) without bias, then a head Linear(4, 4)) to the
 * four tasks with AdamW (`fit`, binary cross-entropy) and keeps the encoder weight B0, a 4 x 40 matrix. The target task
 * is y = 1[w . x > 0] with w = cos(gamma) (u_0 + u_1) / sqrt(2) + sin(gamma) u_4, so gamma is the angle between w and the
 * directions that the source tasks taught. The best linear probe on the features B0 x has accuracy 1 - theta / pi on
 * Gaussian inputs, where theta is the angle between w and its projection on the row space of B0.
 *
 * Four routes adapt the encoder to n labelled target examples, each with SGD (momentum 0.9) for the same number of
 * full-batch steps: the linear probe (a Linear(4, 1) head trained on the frozen features x B0^T), fine-tuning (encoder
 * from B0, a fresh head, everything trained), probing then fine-tuning (as fine-tuning, with the probe's head) and
 * training from scratch (a fresh encoder and head). The weight-space ensemble of WiSE-FT averages the parameters of the
 * probe model and of the model fine-tuned from it.
 */
import { xy } from 'omai-engine/data'
import { binaryCrossEntropyWithLogits } from 'omai-engine/losses'
import { accuracyScore, expectedCalibrationError } from 'omai-engine/metrics'
import { fit, Linear, orthogonal, type Params, Sequential } from 'omai-engine/nn'
import { lstsq } from 'omai-engine/numerics/linalg'
import { adamw, incrementalUpdate, sgd } from 'omai-engine/optim'
import { foldIn, type Key, keyFromPath, normal } from 'omai-engine/random'
import { sigmoid, tensor, toArray, toFlat, type Value } from 'omai-engine/tensor'

/** Input dimension D. */
export const INPUT_DIM = 40
/** Number of pretrained features K (and of source tasks). */
export const FEATURES = 4
/** Source examples used for pretraining. */
const SOURCE_EXAMPLES = 512
/** Full-batch AdamW steps of pretraining. */
export const PRETRAIN_STEPS = 20
const PRETRAIN_RATE = 0.05
/** Test inputs per evaluation. */
const TEST_EXAMPLES = 2000
/** Index of the direction that no source task uses, which the target mixes in at angle gamma. */
const NEW_DIRECTION = FEATURES
/** Dimension of the subspace that in-distribution target inputs span (it contains the new direction). */
export const SPAN_DIM = 20

/** How an adapted model was made. */
export type Route = 'probe' | 'fine-tune' | 'probe-then-fine-tune' | 'scratch'

type Matrix = number[][]

const dot = (a: readonly number[], b: readonly number[]): number => a.reduce((s, v, i) => s + v * (b[i] ?? 0), 0)

/** The orthonormal directions u_0, ..., u_{D-1} of a seed, as the rows of a random orthogonal matrix. */
export function directions(seed: number): Matrix {
  return toArray(orthogonal(keyFromPath(seed, 0), [INPUT_DIM, INPUT_DIM])) as Matrix
}

/** The target direction w(gamma) for an angle in degrees. */
export function targetDirection(u: Matrix, gammaDegrees: number): number[] {
  const g = (gammaDegrees * Math.PI) / 180
  const a = Math.cos(g) / Math.SQRT2
  return (u[0] ?? []).map(
    (_, t) => a * ((u[0]?.[t] ?? 0) + (u[1]?.[t] ?? 0)) + Math.sin(g) * (u[NEW_DIRECTION]?.[t] ?? 0),
  )
}

/** Standard Gaussian inputs, n rows of D. */
function gaussian(key: Key, n: number): Matrix {
  return toArray(normal(key, [n, INPUT_DIM])) as Matrix
}

/** Labels 1[w . x > 0]. */
function labelsOf(x: Matrix, w: readonly number[]): number[] {
  return x.map((r) => (dot(w, r) > 0 ? 1 : 0))
}

const loss = (prediction: Value, target: Value): Value => binaryCrossEntropyWithLogits(prediction, target)

/** A pretrained encoder and how well its pretraining fitted the source tasks. */
export interface Pretrained {
  readonly directions: Matrix
  /** The encoder weight B0, K x D. */
  readonly encoder: Matrix
  /** Mean accuracy of the pretrained network on the four source tasks, on fresh source inputs. */
  readonly sourceAccuracy: number
}

/** Pretrain the encoder on the four source tasks (about 50 ms). */
export function pretrain(seed: number): Pretrained {
  const u = directions(seed)
  const root = keyFromPath(seed, 1)
  const x = gaussian(foldIn(root, 0), SOURCE_EXAMPLES)
  const y = x.map((r) => u.slice(0, FEATURES).map((d) => (dot(d, r) > 0 ? 1 : 0)))
  const net = new Sequential(
    new Linear(INPUT_DIM, FEATURES, { bias: false, key: foldIn(root, 1) }),
    new Linear(FEATURES, FEATURES, { key: foldIn(root, 2) }),
  )
  fit(net, xy(x, y), { loss, optimizer: adamw({ learningRate: PRETRAIN_RATE }), epochs: PRETRAIN_STEPS })
  const test = gaussian(foldIn(root, 3), TEST_EXAMPLES)
  const out = toArray(net.forward(tensor(test))) as Matrix
  let hits = 0
  for (const [i, r] of test.entries())
    for (let j = 0; j < FEATURES; j++) if ((out[i]?.[j] ?? 0) > 0 === dot(u[j] ?? [], r) > 0) hits++
  const encoder = toArray((net.params['0'] as Params)['weight'] as Value) as Matrix
  return { directions: u, encoder, sourceAccuracy: hits / (TEST_EXAMPLES * FEATURES) }
}

/** Accuracy 1 - theta / pi of the best linear probe on Gaussian inputs, theta the angle from w to the encoder's row space. */
export function probeCeiling(encoder: Matrix, w: readonly number[]): number {
  const bt = (encoder[0] ?? []).map((_, t) => encoder.map((row) => row[t] ?? 0))
  const c = toFlat(lstsq(tensor(bt), tensor([...w])))
  const p = bt.map((row) => dot(row, c))
  const cos = dot(p, w) / Math.sqrt(dot(p, p) * dot(w, w))
  return 1 - Math.acos(Math.min(1, Math.max(-1, cos))) / Math.PI
}

/** Options shared by the routes. */
export interface AdaptOptions {
  readonly learningRate: number
  readonly steps: number
  /** Key of the fresh head and, for training from scratch, the fresh encoder. */
  readonly key: Key
}

/** An encoder-and-head network, the encoder set to the given weight when there is one. */
function network(encoder: Matrix | null, head: Params | null, key: Key): Sequential {
  const net = new Sequential(
    new Linear(INPUT_DIM, FEATURES, { bias: false, key: foldIn(key, 0) }),
    new Linear(FEATURES, 1, { key: foldIn(key, 1) }),
  )
  net.setParams({
    '0': encoder === null ? (net.params['0'] as Params) : { weight: tensor(encoder) },
    '1': head ?? (net.params['1'] as Params),
  })
  return net
}

const optimiser = (rate: number) => sgd({ learningRate: rate, momentum: 0.9 })

/** The linear probe: a head trained on the frozen features x B0^T. Returns the head's parameters. */
function probeHead(encoder: Matrix, x: Matrix, y: readonly number[], o: AdaptOptions): Params {
  const features = x.map((r) => encoder.map((row) => dot(row, r)))
  const head = new Linear(FEATURES, 1, { key: foldIn(o.key, 1) })
  fit(
    head,
    xy(
      features,
      y.map((v) => [v]),
    ),
    { loss, optimizer: optimiser(o.learningRate), epochs: o.steps },
  )
  return head.params
}

/** Adapt the pretrained encoder by one route; the probe comes back as the network with the frozen encoder. */
export function adapt(route: Route, encoder: Matrix, x: Matrix, y: readonly number[], o: AdaptOptions): Sequential {
  if (route === 'probe') return network(encoder, probeHead(encoder, x, y, o), o.key)
  const start =
    route === 'scratch'
      ? network(null, null, foldIn(o.key, 2))
      : network(encoder, route === 'probe-then-fine-tune' ? probeHead(encoder, x, y, o) : null, o.key)
  fit(
    start,
    xy(
      x,
      y.map((v) => [v]),
    ),
    { loss, optimizer: optimiser(o.learningRate), epochs: o.steps },
  )
  return start
}

/** Accuracy and expected calibration error (top-label, 10 bins) of a network on labelled inputs. */
export function score(net: Sequential, x: Matrix, y: readonly number[]): { accuracy: number; ece: number } {
  const p = toFlat(sigmoid(net.forward(tensor(x))))
  const accuracy = accuracyScore(
    [...y],
    p.map((q) => (q > 0.5 ? 1 : 0)),
  ).estimate.value
  const ece = expectedCalibrationError(
    [...y],
    p.map((q) => [1 - q, q]),
    { nBins: 10 },
  ).estimate.value
  return { accuracy, ece }
}

/** WiSE-FT: the network whose parameters are (1 - alpha) theta_0 + alpha theta_1. */
export function weightAverage(start: Sequential, end: Sequential, alpha: number): Sequential {
  const net = network(null, null, keyFromPath(0, 0))
  net.setParams(incrementalUpdate(end.params, start.params, alpha) as Params)
  return net
}

/** Input of {@link labelSweep}. */
export interface LabelSweepInput {
  /** Angle in degrees between the target direction and the pretrained directions. */
  readonly gamma: number
  readonly learningRate: number
  readonly steps: number
  readonly seed: number
}

/** Test accuracy of each route against the number of labelled target examples. */
export interface LabelSweepResult {
  readonly input: LabelSweepInput
  readonly labels: readonly number[]
  readonly accuracy: Readonly<Record<Route, readonly number[]>>
  /** Accuracy of the best linear probe on the pretrained features. */
  readonly ceiling: number
  readonly sourceAccuracy: number
}

/** Labelled set sizes of the sweep. */
export const LABEL_GRID = [4, 8, 16, 32, 64, 128, 256]
/** Independent labelled sets averaged at each size. */
export const REPEATS = 2
const ROUTES: readonly Route[] = ['probe', 'fine-tune', 'probe-then-fine-tune', 'scratch']

/** Each route's target accuracy as the labelled set grows, averaged over {@link REPEATS} draws (about 1.5 s). */
export function labelSweep(input: LabelSweepInput, progress: (fraction: number) => void = () => {}): LabelSweepResult {
  const { encoder, directions: u, sourceAccuracy } = pretrain(input.seed)
  const w = targetDirection(u, input.gamma)
  const root = keyFromPath(input.seed, 2)
  const test = gaussian(foldIn(root, 0), TEST_EXAMPLES)
  const testY = labelsOf(test, w)
  const sums: Record<Route, number[]> = {
    probe: LABEL_GRID.map(() => 0),
    'fine-tune': LABEL_GRID.map(() => 0),
    'probe-then-fine-tune': LABEL_GRID.map(() => 0),
    scratch: LABEL_GRID.map(() => 0),
  }
  const total = REPEATS * LABEL_GRID.length
  for (let r = 0; r < REPEATS; r++) {
    const pool = gaussian(foldIn(root, 10 + r), LABEL_GRID[LABEL_GRID.length - 1] ?? 0)
    for (const [i, n] of LABEL_GRID.entries()) {
      const x = pool.slice(0, n)
      const y = labelsOf(x, w)
      const o: AdaptOptions = { learningRate: input.learningRate, steps: input.steps, key: foldIn(root, 100 + r) }
      for (const route of ROUTES) {
        const a = score(adapt(route, encoder, x, y, o), test, testY).accuracy
        sums[route][i] = (sums[route][i] ?? 0) + a / REPEATS
      }
      progress((r * LABEL_GRID.length + i + 1) / total)
    }
  }
  return { input, labels: LABEL_GRID, accuracy: sums, ceiling: probeCeiling(encoder, w), sourceAccuracy }
}

/** Input of {@link shiftStudy}. */
export interface ShiftStudyInput {
  readonly gamma: number
  /** Labelled in-distribution target examples. */
  readonly labels: number
  readonly learningRate: number
  readonly steps: number
  readonly seed: number
}

/** A route evaluated under shift, in the order of {@link SHIFT_ROUTES}. */
export type ShiftRoute = 'probe' | 'fine-tune' | 'probe-then-fine-tune' | 'wise-ft'
export const SHIFT_ROUTES: readonly ShiftRoute[] = ['probe', 'fine-tune', 'probe-then-fine-tune', 'wise-ft']
/** The mixing weight of WiSE-FT (Wortsman et al.'s default). */
export const WISE_ALPHA = 0.5
/** Shift sizes s: out-of-distribution inputs add s times a Gaussian outside the training span. */
export const SHIFT_GRID = Array.from({ length: 13 }, (_, i) => i * 0.25)

/** Accuracy and calibration error of each route as the shift grows, and how far fine-tuning moved the features. */
export interface ShiftStudyResult {
  readonly input: ShiftStudyInput
  readonly shifts: readonly number[]
  readonly accuracy: Readonly<Record<ShiftRoute, readonly number[]>>
  readonly ece: Readonly<Record<ShiftRoute, readonly number[]>>
  /** Frobenius norm of the change of the encoder by fine-tuning, inside and outside the span of the training inputs. */
  readonly featureChange: { readonly inside: number; readonly outside: number }
  readonly ceiling: number
}

/** An orthonormal basis whose first SPAN_DIM rows span the in-distribution inputs; the first row is u_4. */
function spanBasis(u: Matrix, key: Key): Matrix {
  const basis: Matrix = [u[NEW_DIRECTION] ?? []]
  const candidates = toArray(orthogonal(key, [INPUT_DIM, INPUT_DIM])) as Matrix
  for (const c of candidates) {
    let v = [...c]
    for (const b of basis) {
      const k = dot(v, b)
      v = v.map((x, t) => x - k * (b[t] ?? 0))
    }
    const norm = Math.sqrt(dot(v, v))
    if (norm > 1e-6) basis.push(v.map((x) => x / norm))
    if (basis.length === INPUT_DIM) break
  }
  return basis
}

/** Components of the rows of z along the given orthonormal rows. */
const project = (z: Matrix, rows: Matrix): Matrix =>
  z.map((r) => {
    const out = new Array<number>(INPUT_DIM).fill(0)
    for (const b of rows) {
      const k = dot(r, b)
      for (let t = 0; t < INPUT_DIM; t++) out[t] = (out[t] ?? 0) + k * (b[t] ?? 0)
    }
    return out
  })

/**
 * Probe, fine-tune, probe-then-fine-tune and WiSE-FT trained on inputs that span a 20-dimensional subspace, and scored on
 * inputs moved off it by a growing shift (about 0.3 s).
 */
export function shiftStudy(input: ShiftStudyInput, progress: (fraction: number) => void = () => {}): ShiftStudyResult {
  const { encoder, directions: u } = pretrain(input.seed)
  const w = targetDirection(u, input.gamma)
  const root = keyFromPath(input.seed, 3)
  const basis = spanBasis(u, foldIn(root, 0))
  const inside = basis.slice(0, SPAN_DIM)
  const outside = basis.slice(SPAN_DIM)
  const x = project(gaussian(foldIn(root, 1), input.labels), inside)
  const y = labelsOf(x, w)
  const o: AdaptOptions = { learningRate: input.learningRate, steps: input.steps, key: foldIn(root, 2) }
  const probe = adapt('probe', encoder, x, y, o)
  progress(0.2)
  const tuned = adapt('fine-tune', encoder, x, y, o)
  progress(0.5)
  const lpft = network(encoder, probe.params['1'] as Params, o.key)
  fit(
    lpft,
    xy(
      x,
      y.map((v) => [v]),
    ),
    { loss, optimizer: optimiser(o.learningRate), epochs: o.steps },
  )
  progress(0.8)
  const models: Record<ShiftRoute, Sequential> = {
    probe,
    'fine-tune': tuned,
    'probe-then-fine-tune': lpft,
    'wise-ft': weightAverage(probe, lpft, WISE_ALPHA),
  }
  const z = gaussian(foldIn(root, 3), TEST_EXAMPLES)
  const zIn = project(z, inside)
  const zOut = project(gaussian(foldIn(root, 4), TEST_EXAMPLES), outside)
  const accuracy: Record<ShiftRoute, number[]> = {
    probe: [],
    'fine-tune': [],
    'probe-then-fine-tune': [],
    'wise-ft': [],
  }
  const ece: Record<ShiftRoute, number[]> = { probe: [], 'fine-tune': [], 'probe-then-fine-tune': [], 'wise-ft': [] }
  for (const s of SHIFT_GRID) {
    const xs = zIn.map((r, i) => r.map((v, t) => v + s * (zOut[i]?.[t] ?? 0)))
    const ys = labelsOf(xs, w)
    for (const route of SHIFT_ROUTES) {
      const r = score(models[route], xs, ys)
      accuracy[route].push(r.accuracy)
      ece[route].push(r.ece)
    }
  }
  const moved = toArray((tuned.params['0'] as Params)['weight'] as Value) as Matrix
  const delta = moved.map((row, j) => row.map((v, t) => v - (encoder[j]?.[t] ?? 0)))
  const sq = (rows: Matrix) => project(delta, rows).reduce((s, r) => s + dot(r, r), 0)
  progress(1)
  return {
    input,
    shifts: SHIFT_GRID,
    accuracy,
    ece,
    featureChange: { inside: Math.sqrt(sq(inside)), outside: Math.sqrt(sq(outside)) },
    ceiling: probeCeiling(encoder, w),
  }
}
