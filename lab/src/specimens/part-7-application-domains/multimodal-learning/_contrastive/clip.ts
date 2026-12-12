/**
 * A tiny CLIP composed from omai-engine: two encoders (`linear` layers, input → 32 → d with ReLU, He-uniform
 * weights) map the image and caption views onto the unit sphere; training is Adam (`adam`, step 0.01) on the
 * symmetric InfoNCE of in-batch pairs, written as two `crossEntropy`s of the scaled cosine-similarity matrix because the
 * temperature may be learned (CLIP's log logit scale log(1/τ), its scale capped at 100). Checkpoints are scored by
 * Wang & Isola's `alignment` and `uniformity` (omai-engine/learn), zero-shot accuracy against the 24 class captions
 * and top-1 retrieval. Generators yield their share done; the page's worker (`clip.worker.ts`) runs them.
 */
import { valueAndGrad } from 'omai-engine/autodiff'
import { alignment, uniformity } from 'omai-engine/learn'
import { crossEntropy } from 'omai-engine/losses'
import { kaimingUniform, linear, zerosInit } from 'omai-engine/nn'
import { adam, applyUpdates, type GradientTransformation } from 'omai-engine/optim'
import { keyFromPath, permutation } from 'omai-engine/random'
import {
  add,
  div,
  exp,
  matmul,
  maximum,
  minimum,
  mul,
  relu,
  sqrt,
  square,
  sum,
  tensor,
  toArray,
  toFlat,
  transpose,
  type Value,
} from 'omai-engine/tensor'
import { pairedShapes, type PairedShapes, type PairedShapesOptions } from './shapes'

type Rows = number[][]
export type TemperatureSetting = number | 'learned'

/** An encoder's layers as plain arrays (weights `[out][in]`). */
export type Encoder = { w: Rows; b: number[] }[]
/** A two-tower model's parameters, plain so they cross from the worker. */
export interface ClipParams {
  a: Encoder
  b: Encoder
  /** log(1/τ). */
  logScale: number
}

export interface ClipScores {
  /** The symmetric InfoNCE of the evaluation set as one batch. */
  loss: number
  alignment: number
  uniformity: number
  zeroShotSeen: number
  zeroShotHeldOut: number
  zeroShotHeldOutOnly: number
  retrievalTop1: number
}

export interface ClipCheckpoint extends ClipScores {
  step: number
  temperature: number
  params: ClipParams
}

export interface ClipRun {
  config: { hidden: number; dim: number }
  steps: number
  losses: number[]
  temperatures: number[]
  checkpoints: ClipCheckpoint[]
}

export interface ClipOptions {
  dim: number
  batchSize: number
  temperature: TemperatureSetting
  steps: number
  seed: number
  hidden?: number
  every?: number
  initialTemperature?: number
}

export const MAX_SCALE = 100
export const TEST_N = 300

type ValueEncoder = { w: Value; b: Value }[]
type ValueParams = { a: ValueEncoder; b: ValueEncoder; logScale: Value }
type ParamTree = Parameters<GradientTransformation['init']>[0]

const encode = (enc: ValueEncoder, x: Value): Value => reluMlp(enc, x)
function reluMlp(enc: ValueEncoder, x: Value): Value {
  let h = x
  enc.forEach((l, i) => {
    h = linear(h, l.w, l.b)
    if (i < enc.length - 1) h = relu(h)
  })
  return h
}

/** Rows over their norms floored at 1e-12 (torch's F.normalize): a zero row stays zero. */
const unitRows = (z: Value): Value => div(z, maximum(sqrt(sum(square(z), -1, true)), 1e-12))

/** The logit scale 1/τ: the fixed one, or exp(min(log(1/τ), log 100)) from the learned parameter. */
const scaleOf = (logScale: Value, setting: TemperatureSetting): Value | number =>
  setting === 'learned' ? exp(minimum(logScale, Math.log(MAX_SCALE))) : 1 / setting

/** The symmetric InfoNCE of unit embeddings at a logit scale: the mean of the two directions' cross-entropies. */
function symmetricInfoNce(za: Value, zb: Value, scale: Value | number, n: number): Value {
  const logits = mul(matmul(za, transpose(zb)), scale)
  const labels = tensor(Array.from({ length: n }, (_, i) => i))
  return mul(0.5, add(crossEntropy(logits, labels), crossEntropy(transpose(logits), labels)))
}

const toValues = (p: ClipParams): ValueParams => ({
  a: p.a.map((l) => ({ w: tensor(l.w), b: tensor(l.b) })),
  b: p.b.map((l) => ({ w: tensor(l.w), b: tensor(l.b) })),
  logScale: tensor([p.logScale]),
})
const toPlain = (p: ValueParams): ClipParams => ({
  a: p.a.map((l) => ({ w: toArray(l.w) as Rows, b: Array.from(toFlat(l.b)) })),
  b: p.b.map((l) => ({ w: toArray(l.w) as Rows, b: Array.from(toFlat(l.b)) })),
  logScale: toFlat(p.logScale)[0],
})

/** τ of parameters under a setting. */
export const temperatureOf = (p: ClipParams, setting: TemperatureSetting) =>
  setting === 'learned' ? Math.exp(-Math.min(p.logScale, Math.log(MAX_SCALE))) : setting

/** The unit-norm embeddings of rows of one view. */
export function embed(p: ClipParams, rows: Rows, view: 'a' | 'b'): Rows {
  if (rows.length === 0) return []
  const v = toValues(p)
  return toArray(unitRows(encode(view === 'a' ? v.a : v.b, tensor(rows)))) as Rows
}

/** Inner products of two sets of rows, `[n][m]` (cosines for unit rows). */
export const similarities = (za: Rows, zb: Rows): Rows =>
  za.map((a) => zb.map((b) => a.reduce((s, v, k) => s + v * (b[k] ?? 0), 0)))

/** Each row's class: the most similar prototype among the candidates (default all). */
export function zeroShot(za: Rows, zp: Rows, candidates?: readonly number[]): number[] {
  const classes = candidates ?? zp.map((_, k) => k)
  return similarities(za, zp).map((s) => classes.reduce((best, k) => (s[k] > s[best] ? k : best), classes[0]))
}

/** The k rows of `keys` most similar to `query`, best first. */
export function retrieve(query: readonly number[], keys: Rows, k: number) {
  const sims = keys.map((r) => r.reduce((s, v, c) => s + v * (query[c] ?? 0), 0))
  const index = sims
    .map((_, j) => j)
    .sort((x, y) => sims[y] - sims[x])
    .slice(0, k)
  return { index, similarity: index.map((j) => sims[j]) }
}

const accuracy = (pred: readonly number[], cls: readonly number[], rows: readonly number[]) =>
  rows.length === 0 ? Number.NaN : rows.filter((i) => pred[i] === cls[i]).length / rows.length

type Pairs = PairedShapes

/** Scores of parameters on evaluation pairs. */
export function scoreEmbedding(p: ClipParams, data: Pairs, setting: TemperatureSetting): ClipScores {
  const za = embed(p, data.a, 'a')
  const zb = embed(p, data.b, 'b')
  const n = za.length
  const scale = 1 / temperatureOf(p, setting)
  const loss = toFlat(symmetricInfoNce(tensor(za), tensor(zb), scale, n))[0]
  const cls = data.combination
  const s = similarities(za, zb)
  let hits = 0
  for (let i = 0; i < n; i++) {
    let best = 0
    for (let j = 1; j < n; j++) if (s[i][j] > s[i][best]) best = j
    if (cls[best] === cls[i]) hits++
  }
  const zp = embed(p, data.prototypes, 'b')
  const all = Array.from({ length: n }, (_, i) => i)
  const heldRows = all.filter((i) => data.heldOut[i] === 1)
  const pred = zeroShot(za, zp)
  const heldClasses = [...new Set(heldRows.map((i) => cls[i]))].sort((x, y) => x - y)
  return {
    loss,
    alignment: alignment(za, zb),
    uniformity: 0.5 * (uniformity(za) + uniformity(zb)),
    zeroShotSeen: accuracy(
      pred,
      cls,
      all.filter((i) => data.heldOut[i] === 0),
    ),
    zeroShotHeldOut: accuracy(pred, cls, heldRows),
    zeroShotHeldOutOnly: heldClasses.length > 0 ? accuracy(zeroShot(za, zp, heldClasses), cls, heldRows) : Number.NaN,
    retrievalTop1: hits / Math.max(1, n),
  }
}

/** The knobs of the paired shapes. */
export type Knobs = Omit<PairedShapesOptions, 'include'>

/** The test pairs of a seed: every combination, held out or not (the page rebuilds them as the worker does). */
export const testPairs = (seed: number, knobs: Knobs) =>
  pairedShapes(seed, 'test', { ...knobs, n: TEST_N, include: 'all' })

/** Training and test pairs of a run, from its seed. */
export const clipData = (seed: number, knobs: Knobs) => ({
  train: pairedShapes(seed, 'train', knobs),
  test: testPairs(seed, knobs),
})

/**
 * Train a tiny CLIP: minibatch Adam on shuffled batches (one permutation per epoch), the loss and τ of every step,
 * and checkpoints scored on the test pairs at step 0, every `every` steps and at the end. Yields its share done.
 */
export function* clipRun(train: Pairs, test: Pairs, o: ClipOptions): Generator<number, ClipRun> {
  const hidden = o.hidden ?? 32
  const every = o.every ?? Math.max(1, Math.round(o.steps / 50))
  const key = (...path: (string | number)[]) => keyFromPath(o.seed, 'lab/clip', ...path)
  const tower = (inputs: number, view: string): ValueEncoder =>
    [
      [inputs, hidden],
      [hidden, o.dim],
    ].map(([inp, out], i) => ({ w: kaimingUniform(key('init', view, i), [out, inp]), b: zerosInit([out]) }))
  const tau0 = o.initialTemperature ?? (o.temperature === 'learned' ? 0.1 : o.temperature)
  let params: ValueParams = {
    a: tower(train.a[0]?.length ?? 1, 'a'),
    b: tower(train.b[0]?.length ?? 1, 'b'),
    logScale: tensor([Math.log(1 / tau0)]),
  }
  const n = train.a.length
  const B = Math.min(o.batchSize, n)
  const opt = adam({ learningRate: 0.01 })
  let state = opt.init(params as unknown as ParamTree)
  const lossOf = (p: ValueParams, ids: readonly number[]) => {
    const za = unitRows(encode(p.a, tensor(ids.map((i) => train.a[i]))))
    const zb = unitRows(encode(p.b, tensor(ids.map((i) => train.b[i]))))
    return symmetricInfoNce(za, zb, scaleOf(p.logScale, o.temperature), ids.length)
  }
  let order: number[] = []
  let at = n
  let epoch = 0
  const nextBatch = () => {
    if (at + B > n) {
      order = Array.from(toFlat(permutation(key('epoch', epoch++), n)), Number)
      at = 0
    }
    const ids = order.slice(at, at + B)
    at += B
    return ids
  }
  const plain0 = toPlain(params)
  const checkpoint = (step: number, p: ClipParams): ClipCheckpoint => ({
    step,
    temperature: temperatureOf(p, o.temperature),
    params: p,
    ...scoreEmbedding(p, test, o.temperature),
  })
  const checkpoints = [checkpoint(0, plain0)]
  const losses = [toFlat(lossOf(params, nextBatch()))[0]]
  const temperatures = [temperatureOf(plain0, o.temperature)]
  for (let t = 1; t <= o.steps; t++) {
    const ids = nextBatch()
    const { value, grad } = valueAndGrad((p: ValueParams) => lossOf(p, ids))(params)
    const u = opt.update(grad as unknown as ParamTree, state, params as unknown as ParamTree)
    state = u.state
    params = applyUpdates(params as unknown as ParamTree, u.updates) as unknown as ValueParams
    losses.push(toFlat(value)[0])
    const logScale = toFlat(params.logScale)[0]
    temperatures.push(o.temperature === 'learned' ? Math.exp(-Math.min(logScale, Math.log(MAX_SCALE))) : o.temperature)
    if (t % every === 0 || t === o.steps) {
      checkpoints.push(checkpoint(t, toPlain(params)))
      yield t / o.steps
    }
  }
  return { config: { hidden, dim: o.dim }, steps: o.steps, losses, temperatures, checkpoints }
}

export interface AblationRun extends ClipScores {
  batchSize: number
  temperature: TemperatureSetting
  finalTemperature: number
}

export interface AblationOptions {
  steps: number
  dim: number
  batchSizes: readonly number[]
  temperatures: readonly TemperatureSetting[]
  seed: number
}

/** A job for the page's worker: one training run, or the ablation's grid of runs, on the pairs of a seed. */
export type ClipJob =
  | { kind: 'run'; seed: number; knobs: Knobs; options: ClipOptions }
  | { kind: 'ablation'; seed: number; knobs: Knobs; options: AblationOptions }

/** One run per batch size and temperature, the same steps and initialisation each, scored at the end. */
export function* clipAblation(train: Pairs, test: Pairs, o: AblationOptions): Generator<number, AblationRun[]> {
  const runs: AblationRun[] = []
  const total = o.batchSizes.length * o.temperatures.length
  for (const batchSize of o.batchSizes)
    for (const temperature of o.temperatures) {
      const g = clipRun(train, test, {
        dim: o.dim,
        batchSize,
        temperature,
        steps: o.steps,
        seed: o.seed,
        every: o.steps,
        initialTemperature: temperature === 'learned' ? 0.1 : temperature,
      })
      let r = g.next()
      while (!r.done) {
        yield (runs.length + r.value) / total
        r = g.next()
      }
      const last = r.value.checkpoints[r.value.checkpoints.length - 1]
      const { params: _p, step: _s, temperature: finalTemperature, ...scores } = last
      runs.push({ ...scores, batchSize, temperature, finalTemperature })
    }
  return runs
}
