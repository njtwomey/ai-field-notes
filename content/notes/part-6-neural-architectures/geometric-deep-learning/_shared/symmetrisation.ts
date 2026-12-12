/**
 * The study behind the canonicalisation and frame averaging figure: one PointNet-style backbone (a shared per-point
 * MLP, a max pool and a classifier) made rotation-aware four ways and trained on upright 2-D outlines of bars,
 * ellipses and pins. The layers, loss, optimiser and eigendecomposition are omai calls; the outlines are composed
 * from omai's keyed uniform draws, and the PCA frames and canonical poses are the engine's (through ./frames).
 */
import { crossEntropy } from 'omai-engine/losses'
import { functional, mlp, ReLU, Sequential, setPool, type Params as ModuleParams } from 'omai-engine/nn'
import { adam, minimizer } from 'omai-engine/optim'
import { foldIn, type Key, keyFromPath, uniform } from 'omai-engine/random'
import { argmax, fromStorage, mean, reshape, softmax, tensor, toFlat, type Value } from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'
import { canonicalFrame, framesOf, inFrame, rotateCloud, type SignRule, type Vec2 } from './frames'

/** The shapes, in label order. */
export const SHAPES = ['bar', 'ellipse', 'pin'] as const
/** Points per outline, training outlines (upright), rotated test outlines, and the width of the pooled feature. */
export const POINTS = 20
export const TRAIN = 30
export const TEST = 60
export const WIDTH = 8
/** Upright example outlines for the figure, two per shape, and the angles (degrees) at which each is evaluated. */
export const EXAMPLES = 6
export const ANGLES = Array.from({ length: 73 }, (_, k) => 5 * k)

/** The four ways of handling rotations, with the figure's labels. */
export const METHODS = [
  { value: 'none', label: 'no symmetry' },
  { value: 'augment', label: 'augmentation' },
  { value: 'canonical', label: 'canonicalisation' },
  { value: 'frames', label: 'frame averaging' },
] as const
export type Method = (typeof METHODS)[number]['value']

/** The point at fraction t of the way round the outline of a shape, upright and about 2.4 long. */
function outlinePoint(shape: (typeof SHAPES)[number], t: number): Vec2 {
  if (shape === 'pin') {
    // A straight stick from (-1.3, 0) to (0.35, 0) carrying 45% of the points, and a ring of radius 0.45 round (0.8, 0).
    if (t < 0.45) return [-1.3 + (t / 0.45) * 1.65, 0]
    const a = (2 * Math.PI * (t - 0.45)) / 0.55
    return [0.8 - 0.45 * Math.cos(a), 0.45 * Math.sin(a)]
  }
  if (shape === 'ellipse') return [1.1 * Math.cos(2 * Math.PI * t), 0.65 * Math.sin(2 * Math.PI * t)]
  // The bar: a 2.4 by 0.5 rectangle, its perimeter of 5.8 walked anticlockwise from the corner (1.2, 0.25).
  const s = 5.8 * t
  if (s < 2.4) return [1.2 - s, 0.25]
  if (s < 2.9) return [-1.2, 0.25 - (s - 2.4)]
  if (s < 5.3) return [-1.2 + (s - 2.9), -0.25]
  return [1.2, -0.25 + (s - 5.3)]
}

/**
 * Noisy outlines of a bar, an ellipse or a pin (labels cycle so the classes balance): POINTS points spread evenly along
 * the outline, one at a uniform position in each of POINTS equal stretches, scaled by a factor uniform on [0.9, 1.1],
 * each point jittered by uniform noise of half-width 0.04, and turned by a uniform angle when `rotate` is set (upright
 * otherwise).
 */
export function outlines(key: Key, count: number, rotate: boolean): { clouds: Vec2[][]; labels: number[] } {
  const scales = toFlat(uniform(foldIn(key, 0), [count], { low: 0.9, high: 1.1 }))
  const where = toFlat(uniform(foldIn(key, 1), [count, POINTS]))
  const jitter = toFlat(uniform(foldIn(key, 2), [count, POINTS, 2], { low: -0.04, high: 0.04 }))
  const angles = toFlat(uniform(foldIn(key, 3), [count], { high: 2 * Math.PI }))
  const labels = Array.from({ length: count }, (_, b) => b % SHAPES.length)
  const clouds = labels.map((label, b) => {
    const cloud = Array.from({ length: POINTS }, (_, k): Vec2 => {
      const [x, y] = outlinePoint(SHAPES[label], (k + where[b * POINTS + k]) / POINTS)
      const i = (b * POINTS + k) * 2
      return [scales[b] * x + jitter[i], scales[b] * y + jitter[i + 1]]
    })
    return rotate ? rotateCloud(cloud, angles[b]) : cloud
  })
  return { clouds, labels }
}

/** The upright example outlines of the figure (two per shape), from their own stream. */
export function examples(): { clouds: Vec2[][]; labels: number[] } {
  return outlines(keyFromPath(0, 'symmetrisation/examples'), EXAMPLES, false)
}

/**
 * What the backbone sees under each method: for every input cloud, one list of clouds whose logits are averaged. The
 * frames of all the clouds come from one batched engine call.
 */
export function backboneInputsOf(clouds: readonly (readonly Vec2[])[], method: Method, rule: SignRule): Vec2[][][] {
  if (method === 'none' || method === 'augment') return clouds.map((c) => [[...c]])
  const frames = framesOf(clouds)
  if (method === 'canonical') return clouds.map((c, b) => [inFrame(c, canonicalFrame(frames[b], rule))])
  return clouds.map((c, b) => frames[b].frames.map((f) => inFrame(c, f)))
}

/** What the backbone sees for one cloud under a method. */
export function backboneInputs(cloud: readonly Vec2[], method: Method, rule: SignRule): Vec2[][] {
  return backboneInputsOf([cloud], method, rule)[0]
}

/** φ: a point to WIDTH features through a hidden ReLU layer, with a ReLU on the output; ρ: WIDTH to 3 class logits. */
const PHI = functional(new Sequential(mlp([2, WIDTH, WIDTH]), new ReLU()))
const RHO = functional(mlp([WIDTH, WIDTH, 3]))
type Params = { phi: ModuleParams; rho: ModuleParams }

/** Clouds of POINTS points as one batch [B, POINTS, 2]. */
function batch(clouds: readonly (readonly Vec2[])[]): Value {
  const x = new Float64Array(clouds.length * POINTS * 2)
  clouds.forEach((c, b) => c.forEach(([px, py], k) => x.set([px, py], (b * POINTS + k) * 2)))
  return fromStorage(x, [clouds.length, POINTS, 2], 'float64')
}

/** Logits of B clouds, each seen as `copies` backbone inputs stored copy-major ([copies * B, POINTS, 2]), averaged. */
function logits(p: Params, x: Value, copies: number): Value {
  const [n] = x.shape
  const perPoint = reshape(PHI.apply(p.phi, reshape(x, [n * POINTS, 2])), [n, POINTS, WIDTH])
  const out = RHO.apply(p.rho, setPool(perPoint, undefined, 'max'))
  return copies === 1 ? out : mean(reshape(out, [copies, n / copies, 3]), 0)
}

/** Every cloud's backbone inputs stacked copy-major, so `logits` can average over the copies. */
function stacked(clouds: readonly (readonly Vec2[])[], method: Method, rule: SignRule) {
  const inputs = backboneInputsOf(clouds, method, rule)
  const copies = inputs[0]?.length ?? 1
  return { x: batch(Array.from({ length: copies }, (_, j) => inputs.map((v) => v[j])).flat()), copies }
}

/** The study's settings. */
export interface StudyInput {
  readonly steps: number
  readonly rate: number
  /** Rotated copies of each training outline for augmentation. */
  readonly copies: number
  readonly rule: SignRule
  readonly seed: number
}

/** Each method's test accuracy on rotated outlines, final training loss, and P(true class) of every example at every angle. */
export interface StudyResult {
  readonly accuracy: Record<Method, number>
  readonly loss: Record<Method, number>
  /** curves[method][example][k]: the probability of the example's true shape when it is turned by ANGLES[k] degrees. */
  readonly curves: Record<Method, number[][]>
}

/** The training outlines a method sees, with their labels. */
function trainingSet(method: Method, input: StudyInput) {
  const data = outlines(keyFromPath(0, 'symmetrisation/train', input.seed), TRAIN, false)
  if (method !== 'augment') return { ...stacked(data.clouds, method, input.rule), labels: data.labels }
  const turns = toFlat(
    uniform(keyFromPath(0, 'symmetrisation/augment', input.seed), [input.copies, TRAIN], { high: 2 * Math.PI }),
  )
  const clouds = Array.from({ length: input.copies }, (_, j) =>
    data.clouds.map((c, b) => rotateCloud(c, turns[j * TRAIN + b])),
  ).flat()
  return { x: batch(clouds), copies: 1, labels: Array.from({ length: input.copies }, () => data.labels).flat() }
}

/** Full-batch Adam on one method's training set. */
function train(method: Method, input: StudyInput): { params: Params; loss: number } {
  const set = trainingSet(method, input)
  const y = tensor(set.labels)
  const start: Params = {
    phi: PHI.init(keyFromPath(0, 'symmetrisation/init', input.seed, 0)),
    rho: RHO.init(keyFromPath(0, 'symmetrisation/init', input.seed, 1)),
  }
  const it = iterate(
    minimizer(
      (p) => crossEntropy(logits(p as Params, set.x, set.copies), y),
      start,
      adam({ learningRate: input.rate }),
    ),
    { maxSteps: input.steps },
  )
  let best = { params: start, loss: Number.NaN }
  for (let step = 0; step <= input.steps; step++) {
    const next = it.next()
    if (next.done) break
    if (Number.isFinite(next.value.state.value))
      best = { params: next.value.state.params as Params, loss: next.value.state.value }
  }
  return best
}

/** Class probabilities [B][3] of clouds under a method's trained backbone. */
function probabilities(p: Params, clouds: readonly (readonly Vec2[])[], method: Method, rule: SignRule) {
  const s = stacked(clouds, method, rule)
  const flat = toFlat(softmax(logits(p, s.x, s.copies), -1))
  return clouds.map((_, b) => [flat[b * 3], flat[b * 3 + 1], flat[b * 3 + 2]])
}

/**
 * Train the backbone once per method on the same upright outlines, then measure accuracy on outlines at random angles
 * and the true-class probability of each example as it turns through a full circle.
 */
export function symmetrisationStudy(input: StudyInput, progress?: (fraction: number) => void): StudyResult {
  const test = outlines(keyFromPath(0, 'symmetrisation/test', input.seed), TEST, true)
  const ex = examples()
  const turned = ex.clouds.flatMap((c) => ANGLES.map((deg) => rotateCloud(c, (deg * Math.PI) / 180)))
  const accuracy = {} as Record<Method, number>
  const loss = {} as Record<Method, number>
  const curves = {} as Record<Method, number[][]>
  METHODS.forEach(({ value: method }, m) => {
    const fit = train(method, input)
    loss[method] = fit.loss
    const predicted = toFlat(argmax(tensor(probabilities(fit.params, test.clouds, method, input.rule)), 1))
    accuracy[method] = test.labels.filter((l, i) => predicted[i] === l).length / TEST
    const probs = probabilities(fit.params, turned, method, input.rule)
    curves[method] = ex.labels.map((label, e) => ANGLES.map((_, k) => probs[e * ANGLES.length + k][label]))
    progress?.((m + 1) / METHODS.length)
  })
  return { accuracy, loss, curves }
}
