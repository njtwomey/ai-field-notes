/**
 * Unsupervised domain adaptation on small two-dimensional problems, composed from engine calls. It serves the figures of
 * `comparing-domain-adaptation-methods`, `feature-alignment-methods` and `open-set-and-partial-domain-adaptation`
 * (through `adapt-runs.stage.ts`).
 *
 * Every method trains the same network: a feature extractor of two tanh layers of 16 units (engine `mlp`), a linear
 * label head with one logit per source class, and, for adversarial training, a domain head with one hidden layer of 16
 * units. Training is full batch with Adam (engine `adam`, `valueAndGrad`, `applyUpdates`) on the source
 * cross-entropy plus a weighted alignment term on the features of both domains:
 *
 * - `source-only`: no alignment term;
 * - `importance`: the source cross-entropy weighted by p_T(x) / p_S(x), from a logistic domain classifier on quadratic
 *   features of the inputs (engine `classifierDensityRatio` with a `linearModel`);
 * - `coral`: the engine `coral` loss between the feature covariances (Deep CORAL), on minibatches of 32 per domain;
 * - `mmd`: the engine `mmd` with Gaussian kernels of bandwidths 0.5, 1 and 2 (multi-kernel MMD), on the same
 *   minibatches;
 * - `dann`: the domain head's cross-entropy on the features passed through a gradient reversal layer, with Ganin et
 *   al.'s schedule for the weight, lambda_p = lambda (2 / (1 + exp(-10 p)) - 1) at training progress p.
 *
 * With `classWeighting` (partial domain adaptation, after Cao et al.'s PADA), every 25 steps the class weights
 * gamma_k = mean over target inputs of the predicted probability of class k, divided by their largest value, weight
 * each source example's cross-entropy and domain loss by gamma of its class.
 */
import { stopGradient, valueAndGrad } from 'omai-engine/autodiff'
import { generate } from 'omai-engine/data'
import { makeBlobs, moons } from 'omai-engine/datasets'
import { pca } from 'omai-engine/decomposition'
import { classifierDensityRatio } from 'omai-engine/learn'
import { linearModel } from 'omai-engine/linear'
import { binaryCrossEntropyWithLogits, coral, crossEntropy, mmd } from 'omai-engine/losses'
import { Linear, mlp, type Params, Tanh } from 'omai-engine/nn'
import { adam, applyUpdates } from 'omai-engine/optim'
import { foldIn, keyFromPath, randint } from 'omai-engine/random'
import {
  add,
  concat,
  div,
  mul,
  softmax,
  sub,
  sum,
  take,
  tanh,
  tensor,
  toArray,
  toFlat,
  type Value,
} from 'omai-engine/tensor'

/** The centre of the two moons, about which the target is rotated. */
export const CENTRE: readonly [number, number] = [0.5, 0.25]
/** Width of the feature extractor's layers (and of the features). */
export const WIDTH = 16
/** Rows per domain in the minibatch of the MMD and CORAL terms (the kernel matrix is the cost). */
const ALIGN_BATCH = 32
const BANDWIDTHS = [0.5, 1, 2]
/** Steps between updates of the class weights of partial domain adaptation. */
const REFRESH = 25

export type Method = 'source-only' | 'importance' | 'coral' | 'mmd' | 'dann'

export const METHODS: { value: Method; label: string }[] = [
  { value: 'source-only', label: 'source only' },
  { value: 'importance', label: 'importance weighting' },
  { value: 'coral', label: 'CORAL' },
  { value: 'mmd', label: 'MMD' },
  { value: 'dann', label: 'adversarial (DANN)' },
]

/** The alignment weight each method uses by default in the figures. */
export const DEFAULT_WEIGHT: Record<Method, number> = {
  'source-only': 0,
  importance: 0,
  coral: 100,
  mmd: 1,
  dann: 1,
}

/** Labelled source rows and target rows whose labels are kept for scoring only. */
export interface Domains {
  readonly xs: number[][]
  readonly ys: number[]
  readonly xt: number[][]
  readonly yt: number[]
}

/** Rotate a point about the centre of the moons by an angle in degrees. */
export function rotate(p: readonly number[], degrees: number): [number, number] {
  const a = (degrees * Math.PI) / 180
  const dx = (p[0] ?? 0) - CENTRE[0]
  const dy = (p[1] ?? 0) - CENTRE[1]
  return [CENTRE[0] + Math.cos(a) * dx - Math.sin(a) * dy, CENTRE[1] + Math.sin(a) * dx + Math.cos(a) * dy]
}

/**
 * Source moons (engine `moons`, noise 0.1) and a fresh draw of the moons rotated by `angle` degrees about their
 * centre, n rows each. The target keeps a share `targetShare` of class 1 (one half is the source's share), by taking
 * the first rows of each class from a draw of 4n.
 */
export function rotatedMoons(o: { angle: number; n: number; seed: number; targetShare?: number }): Domains {
  const draw = (part: number, n: number) => {
    const d = generate(moons, { knobs: { n, noise: 0.1, spacing: 'random' }, key: keyFromPath(o.seed, part) }).data
    return { x: toArray(d.x) as number[][], y: Array.from(toFlat(d.y)) }
  }
  const s = draw(0, o.n)
  const pool = draw(1, 4 * o.n)
  const ones = Math.round(o.n * (o.targetShare ?? 0.5))
  const pick = (c: number, k: number) => pool.x.flatMap((x, i) => (pool.y[i] === c ? [x] : [])).slice(0, k)
  const t1 = pick(1, ones)
  const t0 = pick(0, o.n - ones)
  return {
    xs: s.x,
    ys: s.y,
    xt: [...t0, ...t1].map((p) => rotate(p, o.angle)),
    yt: [...t0.map(() => 0), ...t1.map(() => 1)],
  }
}

/** Centres of the three source classes of the label-space problems, and the target's unknown class. */
export const BLOB_CENTRES: readonly (readonly [number, number])[] = [
  [-1.5, 0],
  [0, 1.5],
  [1.5, 0],
]
export const UNKNOWN_CENTRE: readonly [number, number] = [0, -1.5]

/**
 * Three Gaussian source classes (engine `makeBlobs`, spread 0.45, n per class) and a target moved by `offset`. In the
 * `partial` setting the target has classes 0 and 1 only; in the `open-set` setting it has all three plus an unknown
 * class (label 3) at a fourth centre.
 */
export function labelSpaceBlobs(o: {
  setting: 'partial' | 'open-set'
  offset: readonly [number, number]
  n: number
  seed: number
}): Domains {
  const blobs = (part: number, centres: readonly (readonly [number, number])[]) => {
    const d = makeBlobs(keyFromPath(o.seed, part), {
      centers: centres.map((c) => [...c]),
      counts: centres.map(() => o.n),
      sd: 0.45,
    })
    return { x: toArray(d.data.x) as number[][], y: Array.from(toFlat(d.data.y)) }
  }
  const s = blobs(0, BLOB_CENTRES)
  const targetCentres = o.setting === 'partial' ? BLOB_CENTRES.slice(0, 2) : [...BLOB_CENTRES, UNKNOWN_CENTRE]
  const t = blobs(1, targetCentres)
  return { xs: s.x, ys: s.y, xt: t.x.map((p) => [(p[0] ?? 0) + o.offset[0], (p[1] ?? 0) + o.offset[1]]), yt: t.y }
}

const quadratic = (p: readonly number[]) => {
  const a = p[0] ?? 0
  const b = p[1] ?? 0
  return [a, b, a * a, b * b, a * b]
}

/**
 * Importance weights p_T(x) / p_S(x) of the source rows from a logistic domain classifier on quadratic features
 * (engine `classifierDensityRatio`), normalised to mean one.
 */
export function domainClassifierWeights(xs: number[][], xt: number[][]): number[] {
  const ratio = classifierDensityRatio(xs.map(quadratic), xt.map(quadratic), {
    estimator: linearModel({ family: 'binomial', alpha: 1e-2 }),
  })
  const raw = Array.from(toFlat(ratio.trainWeights))
  const m = raw.reduce((s, v) => s + v, 0) / raw.length
  return raw.map((v) => v / m)
}

/**
 * The gradient reversal layer of DANN: the identity on the forward pass, the incoming gradient times -1 on the
 * backward pass, as 2 stopGradient(z) - z. Stands in for a missing engine `gradientReversal` (OMAI_ENGINE_GAPS.md).
 */
export const reverseGradient = (z: Value): Value => sub(mul(2, stopGradient(z)), z)

/** What one adaptation run needs. */
export interface AdaptInput extends Domains {
  readonly method: Method
  /** Number of source classes K; source labels are 0, ..., K - 1. */
  readonly classes: number
  /** Weight of the alignment term (unused by `source-only` and `importance`). */
  readonly weight: number
  readonly steps: number
  readonly rate: number
  readonly seed: number
  /** Partial domain adaptation: weight source classes by the target's predicted class proportions. */
  readonly classWeighting?: boolean
  /** Points at which to report the predicted class probabilities (for decision regions); may be empty. */
  readonly grid: number[][]
}

/** The result of one run, plain arrays only. */
export interface AdaptResult {
  readonly method: Method
  readonly sourceAccuracy: number
  /** Accuracy on the target rows whose label is a source class. */
  readonly targetAccuracy: number
  /** Predicted class and its probability for every target row. */
  readonly targetPrediction: number[]
  readonly targetConfidence: number[]
  /** Predicted class and its probability at each grid point. */
  readonly gridClass: number[]
  readonly gridConfidence: number[]
  /** Source and target features after training, projected on the first two principal axes of the pooled features. */
  readonly sourceFeatures: number[][]
  readonly targetFeatures: number[][]
  /** Squared MMD (Gaussian kernel, bandwidth 1) and CORAL loss between all source and target features. */
  readonly featureMmd: number
  readonly featureCoral: number
  /** The class weights at the end (all 1 without class weighting). */
  readonly classWeights: number[]
}

const argmax = (r: readonly number[]) => r.reduce((b, v, i) => (v > (r[b] ?? -Infinity) ? i : b), 0)

/** Train one network by one method and score it on the target labels. */
export function adapt(input: AdaptInput): AdaptResult {
  const K = input.classes
  const root = keyFromPath(input.seed, 7)
  const extractor = mlp([2, WIDTH, WIDTH], { activation: () => new Tanh(), key: foldIn(root, 0) })
  const head = new Linear(WIDTH, K, { key: foldIn(root, 1) })
  const domainHead = mlp([WIDTH, WIDTH, 1], { activation: () => new Tanh(), key: foldIn(root, 2) })
  type P = { f: Params; h: Params; d: Params }
  let params: P = { f: extractor.params, h: head.params, d: domainHead.params }
  const ns = input.xs.length
  const nt = input.xt.length
  const xs = tensor(input.xs)
  const xt = tensor(input.xt)
  const ys = tensor(input.ys, { dtype: 'int32' })
  const domain = tensor([...input.xs.map(() => [0]), ...input.xt.map(() => [1])])
  const importance = input.method === 'importance' ? domainClassifierWeights(input.xs, input.xt) : null
  const features = (p: P, x: Value) => tanh(extractor.apply(p.f, x))
  const probabilities = (p: P, rows: number[][]) =>
    rows.length === 0 ? [] : (toArray(softmax(head.apply(p.h, features(p, tensor(rows))), -1)) as number[][])
  let gamma = Array.from({ length: K }, () => 1)
  const objective = (p: P, lambda: number, sw: Value, dw: Value, bs: Value, bt: Value): Value => {
    const zs = features(p, xs)
    const terms = crossEntropy(head.apply(p.h, zs), ys, { reduction: 'none' })
    const ce = div(sum(mul(sw, terms)), sum(sw))
    if (input.method === 'source-only' || input.method === 'importance' || lambda === 0) return ce
    const zt = features(p, xt)
    if (input.method === 'coral') return add(ce, mul(lambda, coral(take(zs, bs, 0), take(zt, bt, 0))))
    if (input.method === 'mmd')
      return add(ce, mul(lambda, mmd(take(zs, bs, 0), take(zt, bt, 0), { bandwidths: BANDWIDTHS })))
    const logits = domainHead.apply(p.d, reverseGradient(concat([zs, zt], 0)))
    return add(ce, mul(lambda, binaryCrossEntropyWithLogits(logits, domain, { weight: dw })))
  }
  const optimiser = adam({ learningRate: input.rate })
  let state = optimiser.init(params)
  for (let step = 0; step < input.steps; step++) {
    if (input.classWeighting && step > 0 && step % REFRESH === 0) {
      const probs = probabilities(params, input.xt)
      const avg = gamma.map((_, k) => probs.reduce((s, r) => s + (r[k] ?? 0), 0) / Math.max(1, nt))
      const top = Math.max(...avg)
      gamma = avg.map((v) => v / top)
    }
    const sourceWeight = input.ys.map((c, i) => (importance?.[i] ?? 1) * (gamma[c] ?? 1))
    const sw = tensor(sourceWeight)
    // Source rows weighted by their class weight, target rows by one, each domain's weights summing to one half.
    const ssum = sourceWeight.reduce((s, v) => s + v, 0)
    const dw = tensor([
      ...sourceWeight.map((v) => [((ns + nt) * v) / (2 * ssum)]),
      ...input.xt.map(() => [(ns + nt) / (2 * nt)]),
    ])
    const progress = step / Math.max(1, input.steps - 1)
    const lambda = input.method === 'dann' ? input.weight * (2 / (1 + Math.exp(-10 * progress)) - 1) : input.weight
    const k = foldIn(root, 100 + step)
    const bs = randint(foldIn(k, 0), [Math.min(ALIGN_BATCH, ns)], 0, ns)
    const bt = randint(foldIn(k, 1), [Math.min(ALIGN_BATCH, nt)], 0, nt)
    const { grad } = valueAndGrad((p: P) => objective(p, lambda, sw, dw, bs, bt))(params)
    const u = optimiser.update(grad, state, params)
    state = u.state
    params = applyUpdates(params, u.updates) as P
  }
  const scored = (rows: number[][]) => {
    const pr = probabilities(params, rows)
    return { cls: pr.map(argmax), conf: pr.map((r) => Math.max(...r)) }
  }
  const s = scored(input.xs)
  const t = scored(input.xt)
  const g = scored(input.grid)
  const known = input.yt.flatMap((c, i) => (c < K ? [i] : []))
  const zs = toArray(features(params, xs)) as number[][]
  const zt = toArray(features(params, xt)) as number[][]
  const projected = toArray(
    pca
      .with({ nComponents: 2 })
      .fit({ x: [...zs, ...zt] })
      .transform([...zs, ...zt]),
  ) as number[][]
  return {
    method: input.method,
    sourceAccuracy: s.cls.filter((c, i) => c === input.ys[i]).length / Math.max(1, ns),
    targetAccuracy: known.filter((i) => t.cls[i] === input.yt[i]).length / Math.max(1, known.length),
    targetPrediction: t.cls,
    targetConfidence: t.conf,
    gridClass: g.cls,
    gridConfidence: g.conf,
    sourceFeatures: projected.slice(0, ns),
    targetFeatures: projected.slice(ns),
    featureMmd: toFlat(mmd(zs, zt, { bandwidths: [1] }))[0] ?? 0,
    featureCoral: toFlat(coral(zs, zt))[0] ?? 0,
    classWeights: gamma,
  }
}
