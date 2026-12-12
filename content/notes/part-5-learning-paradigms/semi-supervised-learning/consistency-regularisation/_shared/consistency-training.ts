/**
 * Consistency-regularised training of a small classifier network, composed from engine calls: the network is an omai
 * `mlp` used through `functional`, every step is one Adam update (`adam`, `applyUpdates`) of the gradient
 * (`valueAndGrad`) of the supervised cross-entropy of all labelled points plus a weighted unsupervised term on the
 * unlabelled points, and the run is an omai `Algorithm` driven by `iterate`. The unsupervised term is chosen by
 * `method`:
 *
 * - `supervised`: none (the baseline).
 * - `pi-model`: the squared distance between the softmax outputs of two independently perturbed copies of each input,
 *   gradients through both (Laine and Aila, 2017, §2.1).
 * - `temporal-ensembling`: the squared distance between the output on one perturbed copy and the bias-corrected
 *   running average Z_i / (1 − α^c_i) of the point's past outputs (Laine and Aila, 2017, §2.2); a row enters the loss
 *   once it has an average.
 * - `mean-teacher`: the squared distance between the student's output and that of a teacher whose weights are the
 *   exponential moving average of the student's, each on its own perturbed copy (Tarvainen and Valpola, 2017).
 * - `vat`: the KL divergence between the prediction at the clean input and at the input moved by the virtual
 *   adversarial perturbation of length ε, found by power iteration from a random direction with finite-difference
 *   length ξ (Miyato et al., 2019, Algorithm 1); optionally plus the entropy of the clean predictions.
 * - `uda`: the cross-entropy between the sharpened prediction at the clean input (temperature τ, kept where the
 *   unsharpened confidence exceeds β) and the prediction on a strongly perturbed copy; training-signal annealing drops
 *   labelled points whose true-class probability exceeds η_t (Xie et al., 2020, §2.4 and appendix A.1).
 * - `mixmatch`: guesses averaged over K′ weak copies and sharpened at temperature T, then mixup of the labelled and
 *   unlabelled batches with one λ′ = max(λ, 1 − λ), λ ~ Beta(α, α), per step (Berthelot et al., 2019, Algorithm 1).
 * - `fixmatch`: the cross-entropy between the arg max on a weak copy and the prediction on a strong copy, for the points
 *   whose weak-view confidence passes the threshold rule: `fixed` τ (Sohn et al., 2020), `flexmatch` (Zhang et al.,
 *   2021, eqs. 5, 11 and 12), `freematch` (Wang et al., 2023, eqs. 5 to 7) or `softmatch` (Chen et al., 2023, eq. 7).
 *
 * Perturbations are isotropic Gaussian jitter of sd `weak` or `strong`; the labelled set enters every step whole; the
 * unlabelled batch is all the points (or a fresh uniform subset); the unsupervised weight follows the Gaussian ramp-up
 * λ exp(−5 (1 − t/R)²) for t < R. Per-point diagnostics are plain arrays, row-major n × K for probabilities.
 */
import { grad, valueAndGrad } from 'omai-engine/autodiff'
import { crossEntropy } from 'omai-engine/losses'
import { functional, mlp, Tanh, xavierUniform, type Params } from 'omai-engine/nn'
import { adam, applyUpdates, type GradientTransformation } from 'omai-engine/optim'
import { beta, foldIn, normal, permutation, type Key } from 'omai-engine/random'
import {
  add,
  argmax,
  div,
  fromStorage,
  item,
  log,
  logSoftmax,
  max,
  maximum,
  mean,
  mul,
  norm,
  softmax,
  square,
  sub,
  sum,
  take,
  tensor,
  toFlat,
  treeMap,
  zeros,
  type Tensor,
  type Value,
} from 'omai-engine/tensor'
import type { Algorithm } from 'omai-engine/trace'

/** Threshold rules of `fixmatch`: a fixed τ, or FlexMatch's, FreeMatch's or SoftMatch's adaptive ones. */
export type ConfidenceThresholdRule = 'fixed' | 'flexmatch' | 'freematch' | 'softmatch'
/** Training-signal annealing schedules of UDA: none, or α_t rising as a log, linear or exp curve. */
export type AnnealingSchedule = 'none' | 'log' | 'linear' | 'exp'

/** The unsupervised term; see the file comment. */
export type ConsistencyMethod =
  | { kind: 'supervised' }
  | { kind: 'pi-model' }
  /** `momentum`: the ensemble momentum α (default 0.6). */
  | { kind: 'temporal-ensembling'; momentum?: number }
  /** `decay`: the EMA decay α of the teacher's weights (default 0.99). */
  | { kind: 'mean-teacher'; decay?: number }
  /** `radius` ε (default 0.3), `xi` ξ (default 1e-6), power `iterations` (default 1), `entropy` (default false). */
  | { kind: 'vat'; radius?: number; xi?: number; iterations?: number; entropy?: boolean }
  /** Sharpening `temperature` τ (default 0.4), `confidence` mask β (default 0.8), `annealing` (default none). */
  | { kind: 'uda'; temperature?: number; confidence?: number; annealing?: AnnealingSchedule }
  /** `augmentations` K′ (default 2), sharpening `temperature` T (default 0.5), mixup `alpha` (default 0.75). */
  | { kind: 'mixmatch'; augmentations?: number; temperature?: number; alpha?: number }
  /** `threshold` τ (default 0.95), `thresholds` rule, EMA `momentum` (default 0.999), FlexMatch `warmup`. */
  | { kind: 'fixmatch'; threshold?: number; thresholds?: ConfidenceThresholdRule; momentum?: number; warmup?: boolean }

/** The data of a run. */
export interface ConsistencyProblem {
  /** Labelled inputs, n_L × d. */
  labelledX: Tensor
  /** Their classes in 0, …, K − 1. */
  labelledY: readonly number[]
  /** Unlabelled inputs, n_U × d. */
  unlabelledX: Tensor
  /** The number of classes K ≥ 2. */
  classes: number
  /** True classes of the unlabelled inputs, for diagnostics only (never used to fit). */
  truth?: ArrayLike<number>
}

/** A classifier network as init and apply on explicit parameters (omai `functional`). */
export type Network = ReturnType<typeof network>

/** Two hidden layers of 32 tanh units, inputs 2 to K logits, with Xavier-uniform weights and zero biases. */
export function network(classes: number) {
  const net = functional(mlp([2, 32, 32, classes], { activation: () => new Tanh() }))
  return {
    apply: (p: Params, x: Value): Value => net.apply(p, x),
    init(key: Key): Params {
      const p = net.init(key) as Record<string, { weight: Tensor; bias: Tensor }>
      return Object.fromEntries(
        Object.entries(p).map(([name, layer], i) => [
          name,
          { weight: xavierUniform(foldIn(key, i), layer.weight.shape), bias: zeros(layer.bias.shape) },
        ]),
      ) as Params
    },
  }
}

/** Options of `consistencyTraining`. */
export interface ConsistencyOptions {
  model: Network
  method: ConsistencyMethod
  /** The parameters to start from. */
  start: Params
  /** The unsupervised weight λ_u (default 1). */
  weight?: number
  /** Steps R of the Gaussian ramp-up of λ_u (default 0: none). */
  rampUp?: number
  /** Planned steps T, for UDA's annealing schedule (default 500). */
  steps?: number
  /** Unlabelled points per step (default all of them). */
  batch?: number
  /** Standard deviation of the weak jitter (default 0.05). */
  weak?: number
  /** Standard deviation of the strong jitter (default 0.25). */
  strong?: number
  /** Adam's step size (default 0.01). */
  rate?: number
}

/** The state after t updates; per-point diagnostics hold the values of the last step whose batch contained the point. */
export interface ConsistencyState {
  t: number
  params: Params
  optimizer: unknown
  /** Mean teacher's EMA weights; null for the other methods. */
  teacher: Params | null
  /** Temporal ensembling's accumulated outputs Z, row-major n_U × K, and the update count of each row. */
  ensemble: Float64Array
  ensembleCounts: Int32Array
  /** FlexMatch's mark of each unlabelled point: its class when last predicted above τ, else −1. */
  marks: Int32Array
  /** FreeMatch's global threshold, or SoftMatch's mean confidence μ_t (NaN otherwise). */
  confidenceMean: number
  /** SoftMatch's confidence variance σ_t² (NaN otherwise). */
  confidenceVariance: number
  /** FreeMatch's EMA of the mean class probabilities (empty otherwise). */
  classMean: number[]
  loss: number
  supervisedLoss: number
  /** The unsupervised part, before weighting. */
  unsupervisedLoss: number
  weight: number
  /** Each unlabelled point's weight in the unsupervised term, in [0, 1]. */
  mask: Float64Array
  /** The target distribution of each unlabelled point, n_U × K. */
  targets: Float64Array
  /** The arg max of each target (the pseudo-label), −1 before the point has one. */
  pseudo: Int32Array
  /** Mean of the mask over the step's batch. */
  maskRate: number
  /** Mask-weighted accuracy of the batch's pseudo-labels against `truth`. */
  pseudoAccuracy: number
  /** The per-class thresholds of the step (`fixmatch`; SoftMatch reports μ_t for every class). */
  thresholds: number[]
  /** Fraction of labelled points kept by UDA's annealing (1 otherwise). */
  labelledKept: number
  /** VAT's adversarial perturbation of each unlabelled point, n_U × d (empty otherwise). */
  perturbation: Float64Array
  diverged: boolean
}

const EMPTY = new Float64Array(0)
/** Sub-keys of a step's key. */
const BATCH = 0
const VIEW = 1
const GUESS = 2
const LABELLED = 3
const SHUFFLE = 4
const MIXUP = 5
const DIRECTION = 6

/** The class probabilities of a network on `x`, row-major. */
export function probabilities(model: Network, params: Params, x: Value): Float64Array {
  return Float64Array.from(toFlat(softmax(model.apply(params, x), 1)))
}

/** UDA's training-signal annealing threshold η_t = α_t (1 − 1/K) + 1/K at step t of T; 1 for `none`. */
export function annealingThreshold(schedule: AnnealingSchedule, t: number, T: number, K: number): number {
  if (schedule === 'none') return 1
  const r = Math.min(1, t / T)
  const a = schedule === 'log' ? 1 - Math.exp(-5 * r) : schedule === 'linear' ? r : Math.exp(5 * (r - 1))
  return a * (1 - 1 / K) + 1 / K
}

/** FlexMatch's per-class thresholds M(β(c)) τ with M(x) = x / (2 − x), from the confident class counts σ(c). */
export function flexMatchThresholds(counts: readonly number[], N: number, tau: number, warmup = true): number[] {
  const top = Math.max(...counts)
  const unused = N - counts.reduce((a, b) => a + b, 0)
  const denominator = warmup ? Math.max(top, unused) : top
  return counts.map((c) => {
    const b = denominator > 0 ? c / denominator : 0
    return (b / (2 - b)) * tau
  })
}

/** The Gaussian ramp-up weight λ exp(−5 (1 − t/R)²) for t < R, else λ; R ≤ 0 turns it off. */
export function rampUpWeight(weight: number, t: number, R: number): number {
  if (!(R > 0) || t >= R) return weight
  const r = t / R
  return weight * Math.exp(-5 * (1 - r) * (1 - r))
}

/** Rows normalised to unit Euclidean length (a zero row stays zero). */
const unitRows = (v: Value): Value => div(v, maximum(norm(v, 2, 1, true), 1e-300))
/** The mean over rows of the squared distance between probability rows, divided by K. */
const squaredDistance = (p: Value, q: Value, K: number): Value => mul(mean(sum(square(sub(p, q)), -1)), 1 / K)
/** The arg max and the top probability of each row. */
function topOf(p: Float64Array, K: number): { cls: number[]; conf: number[] } {
  const t = fromStorage(p, [p.length / K, K], 'float64')
  return { cls: toFlat(argmax(t, 1)), conf: toFlat(max(t, 1)) }
}
/** The mean KL divergence of softmax(logits) from constant target rows. */
function klFromTargets(targets: Float64Array, logits: Value, n: number, K: number): Value {
  let negativeEntropy = 0
  for (const v of targets) if (v > 0) negativeEntropy += v * Math.log(v)
  return add(crossEntropy(logits, fromStorage(targets, [n, K], 'float64')), negativeEntropy / n)
}

/** Consistency-regularised training as an omai `Algorithm`; see the file comment. */
export function consistencyTraining(
  problem: ConsistencyProblem,
  options: ConsistencyOptions,
): Algorithm<ConsistencyState> {
  const { labelledX, labelledY, unlabelledX, classes: K, truth } = problem
  const { model, method } = options
  const lambda = options.weight ?? 1
  const R = options.rampUp ?? 0
  const T = options.steps ?? 500
  const sdWeak = options.weak ?? 0.05
  const sdStrong = options.strong ?? 0.25
  const rule: GradientTransformation = adam({ learningRate: options.rate ?? 0.01 })
  const nL = labelledX.shape[0] ?? 0
  const nU = unlabelledX.shape[0] ?? 0
  const d = unlabelledX.shape[1] ?? 0
  const B = Math.min(nU, Math.max(1, Math.round(options.batch ?? nU)))
  const augment = (x: Value, strength: 'weak' | 'strong', key: Key): Value => {
    const sd = strength === 'weak' ? sdWeak : sdStrong
    return sd > 0 ? add(x, normal(key, x.shape, { scale: sd })) : x
  }
  const yL = tensor([...labelledY], { dtype: 'int32' })
  const oneHotL = new Float64Array(nL * K)
  labelledY.forEach((c, i) => (oneHotL[i * K + c] = 1))
  const allRows = Array.from({ length: nU }, (_, i) => i)
  const adaptive = method.kind === 'fixmatch' ? (method.thresholds ?? 'fixed') : 'fixed'
  const view = (key: Key, k: number) => foldIn(foldIn(key, VIEW), k)

  return {
    name: `consistencyTraining(${method.kind})`,
    config: { method: method.kind },
    init: () => ({
      t: 0,
      params: options.start,
      optimizer: rule.init(options.start),
      teacher: method.kind === 'mean-teacher' ? options.start : null,
      ensemble: method.kind === 'temporal-ensembling' ? new Float64Array(nU * K) : EMPTY,
      ensembleCounts: new Int32Array(method.kind === 'temporal-ensembling' ? nU : 0),
      marks: new Int32Array(adaptive === 'flexmatch' ? nU : 0).fill(-1),
      confidenceMean: adaptive === 'freematch' || adaptive === 'softmatch' ? 1 / K : NaN,
      confidenceVariance: adaptive === 'softmatch' ? 1 : NaN,
      classMean: adaptive === 'freematch' ? new Array<number>(K).fill(1 / K) : [],
      loss: NaN,
      supervisedLoss: NaN,
      unsupervisedLoss: NaN,
      weight: NaN,
      mask: new Float64Array(nU),
      targets: new Float64Array(nU * K),
      pseudo: new Int32Array(nU).fill(-1),
      maskRate: NaN,
      pseudoAccuracy: NaN,
      thresholds: [],
      labelledKept: 1,
      perturbation: method.kind === 'vat' ? new Float64Array(nU * d) : EMPTY,
      diverged: false,
    }),
    step(state, ctx) {
      const t = state.t
      const key = ctx.key
      const params = state.params
      const w = rampUpWeight(lambda, t, R)
      const rows = B === nU ? allRows : toFlat(permutation(foldIn(key, BATCH), nU)).slice(0, B)
      const nB = rows.length
      const xU: Value = B === nU ? unlabelledX : take(unlabelledX, tensor(rows, { dtype: 'int32' }), 0)
      const next: Partial<ConsistencyState> = {}
      let mask: Float64Array = new Float64Array(nB).fill(1)
      let targets: Float64Array = new Float64Array(nB * K)
      let hasTarget = true
      let thresholds: number[] = []
      let labelledKept = 1
      let supervised = (p: Params): Value => crossEntropy(model.apply(p, labelledX), yL)
      let unsupervised: ((p: Params) => Value) | null = null

      switch (method.kind) {
        case 'supervised':
          mask = new Float64Array(nB)
          hasTarget = false
          break
        case 'pi-model': {
          const a = augment(xU, 'weak', view(key, 0))
          const b = augment(xU, 'weak', view(key, 1))
          targets = probabilities(model, params, b)
          unsupervised = (p) => squaredDistance(softmax(model.apply(p, a), 1), softmax(model.apply(p, b), 1), K)
          break
        }
        case 'temporal-ensembling': {
          const alpha = method.momentum ?? 0.6
          const a = augment(xU, 'weak', view(key, 0))
          const z = probabilities(model, params, a)
          const Z = Float64Array.from(state.ensemble)
          const counts = Int32Array.from(state.ensembleCounts)
          for (let r = 0; r < nB; r++) {
            const i = rows[r]
            const c = counts[i]
            if (c > 0) for (let k = 0; k < K; k++) targets[r * K + k] = Z[i * K + k] / (1 - alpha ** c)
            else mask[r] = 0
          }
          const target = fromStorage(Float64Array.from(targets), [nB, K], 'float64')
          const m = fromStorage(Float64Array.from(mask), [nB, 1], 'float64')
          unsupervised = (p) => mul(mean(sum(mul(m, square(sub(softmax(model.apply(p, a), 1), target))), -1)), 1 / K)
          for (let r = 0; r < nB; r++) {
            const i = rows[r]
            for (let k = 0; k < K; k++) Z[i * K + k] = alpha * Z[i * K + k] + (1 - alpha) * z[r * K + k]
            counts[i]++
          }
          next.ensemble = Z
          next.ensembleCounts = counts
          break
        }
        case 'mean-teacher': {
          const a = augment(xU, 'weak', view(key, 0))
          const b = augment(xU, 'weak', view(key, 1))
          targets = probabilities(model, state.teacher ?? params, b)
          const target = fromStorage(Float64Array.from(targets), [nB, K], 'float64')
          unsupervised = (p) => squaredDistance(softmax(model.apply(p, a), 1), target, K)
          break
        }
        case 'vat': {
          const eps = method.radius ?? 0.3
          const xi = method.xi ?? 1e-6
          targets = probabilities(model, params, xU)
          const fixed = targets
          const kl = (r: Value): Value => klFromTargets(fixed, model.apply(params, add(xU, r)), nB, K)
          let dir = unitRows(normal(foldIn(key, DIRECTION), [nB, d]))
          for (let k = 0; k < (method.iterations ?? 1); k++) dir = unitRows(grad(kl)(mul(dir, xi)))
          const r = mul(dir, eps)
          const moved = add(xU, r)
          const flat = toFlat(r)
          const P = Float64Array.from(state.perturbation)
          for (let q = 0; q < nB; q++) for (let j = 0; j < d; j++) P[rows[q] * d + j] = flat[q * d + j]
          next.perturbation = P
          const entropy = method.entropy ?? false
          unsupervised = (p) => {
            const vat = klFromTargets(fixed, model.apply(p, moved), nB, K)
            if (!entropy) return vat
            const logits = model.apply(p, xU)
            return add(vat, mul(sum(mul(softmax(logits, 1), logSoftmax(logits, 1))), -1 / nB))
          }
          break
        }
        case 'uda': {
          const tau = method.temperature ?? 0.4
          const beta0 = method.confidence ?? 0.8
          const logits = model.apply(params, xU)
          const p = Float64Array.from(toFlat(softmax(logits, 1)))
          targets = Float64Array.from(toFlat(softmax(div(logits, tau), 1)))
          const { conf } = topOf(p, K)
          mask = Float64Array.from(conf, (c) => (c > beta0 ? 1 : 0))
          const strong = augment(xU, 'strong', view(key, 0))
          const target = fromStorage(
            Float64Array.from(targets, (v, j) => v * mask[Math.floor(j / K)]),
            [nB, K],
            'float64',
          )
          unsupervised = (q) => crossEntropy(model.apply(q, strong), target)
          const eta = annealingThreshold(method.annealing ?? 'none', t, T, K)
          const pL = probabilities(model, params, labelledX)
          const keep = labelledY.map((c, i) => (pL[i * K + c] > eta ? 0 : 1))
          const kept = keep.reduce((a: number, b: number) => a + b, 0)
          labelledKept = kept / nL
          const kt = fromStorage(
            Float64Array.from(oneHotL, (v, j) => v * keep[Math.floor(j / K)]),
            [nL, K],
            'float64',
          )
          supervised = (q) =>
            kept === 0 ? tensor(0) : mul(crossEntropy(model.apply(q, labelledX), kt, { reduction: 'sum' }), 1 / kept)
          break
        }
        case 'mixmatch': {
          const Kp = method.augmentations ?? 2
          const Tm = method.temperature ?? 0.5
          const alpha = method.alpha ?? 0.75
          const views = Array.from({ length: Kp }, (_, k) => augment(xU, 'weak', foldIn(foldIn(key, GUESS), k)))
          const avg = new Float64Array(nB * K)
          for (const v of views) probabilities(model, params, v).forEach((x, j) => (avg[j] += x / Kp))
          // Sharpening p^(1/T) / Σ p^(1/T), as the softmax of log p / T.
          targets = Float64Array.from(toFlat(softmax(div(log(fromStorage(avg, [nB, K], 'float64')), Tm), 1)))
          const total = nL + Kp * nB
          const X = new Float64Array(total * d)
          const Y = new Float64Array(total * K)
          X.set(toFlat(augment(labelledX, 'weak', foldIn(key, LABELLED))), 0)
          Y.set(oneHotL, 0)
          views.forEach((v, k) => {
            X.set(toFlat(v), (nL + k * nB) * d)
            Y.set(targets, (nL + k * nB) * K)
          })
          const order = toFlat(permutation(foldIn(key, SHUFFLE), total))
          const draw = alpha > 0 ? item(beta(foldIn(key, MIXUP), [], alpha, alpha)) : 1
          const lam = Math.max(draw, 1 - draw)
          const MX = new Float64Array(total * d)
          const MY = new Float64Array(total * K)
          for (let i = 0; i < total; i++) {
            const j = order[i]
            for (let c = 0; c < d; c++) MX[i * d + c] = lam * X[i * d + c] + (1 - lam) * X[j * d + c]
            for (let c = 0; c < K; c++) MY[i * K + c] = lam * Y[i * K + c] + (1 - lam) * Y[j * K + c]
          }
          const mxL = fromStorage(MX.slice(0, nL * d), [nL, d], 'float64')
          const myL = fromStorage(MY.slice(0, nL * K), [nL, K], 'float64')
          const mxU = fromStorage(MX.slice(nL * d), [Kp * nB, d], 'float64')
          const myU = fromStorage(MY.slice(nL * K), [Kp * nB, K], 'float64')
          supervised = (q) => crossEntropy(model.apply(q, mxL), myL)
          unsupervised = (q) => squaredDistance(softmax(model.apply(q, mxU), 1), myU, K)
          break
        }
        case 'fixmatch': {
          const tau = method.threshold ?? 0.95
          const m = method.momentum ?? 0.999
          const weakX = augment(xU, 'weak', view(key, 0))
          const strongX = augment(xU, 'strong', view(key, 1))
          const q = probabilities(model, params, weakX)
          const { cls, conf } = topOf(q, K)
          targets = new Float64Array(nB * K)
          cls.forEach((c, i) => (targets[i * K + c] = 1))
          if (adaptive === 'fixed') {
            thresholds = new Array<number>(K).fill(tau)
            mask = Float64Array.from(conf, (c) => (c >= tau ? 1 : 0))
          } else if (adaptive === 'flexmatch') {
            const counts = new Array<number>(K).fill(0)
            for (const c of state.marks) if (c >= 0) counts[c]++
            thresholds = flexMatchThresholds(counts, nU, tau, method.warmup ?? true)
            mask = Float64Array.from(conf, (c, i) => (c > thresholds[cls[i]] ? 1 : 0))
            const marks = Int32Array.from(state.marks)
            for (let r = 0; r < nB; r++) if (conf[r] > tau) marks[rows[r]] = cls[r]
            next.marks = marks
          } else if (adaptive === 'freematch') {
            let meanConf = 0
            const classMean = new Array<number>(K).fill(0)
            for (let i = 0; i < nB; i++) {
              meanConf += conf[i] / nB
              for (let k = 0; k < K; k++) classMean[k] += q[i * K + k] / nB
            }
            const global = m * state.confidenceMean + (1 - m) * meanConf
            const local = state.classMean.map((v, k) => m * v + (1 - m) * classMean[k])
            const top = Math.max(...local)
            thresholds = local.map((v) => (v / top) * global)
            mask = Float64Array.from(conf, (c, i) => (c > thresholds[cls[i]] ? 1 : 0))
            next.confidenceMean = global
            next.classMean = local
          } else {
            let mu = 0
            for (let i = 0; i < nB; i++) mu += conf[i] / nB
            let v = 0
            for (let i = 0; i < nB; i++) v += (conf[i] - mu) ** 2 / Math.max(1, nB - 1)
            const muT = m * state.confidenceMean + (1 - m) * mu
            const varT = m * state.confidenceVariance + (1 - m) * v
            thresholds = new Array<number>(K).fill(muT)
            mask = Float64Array.from(conf, (c) => (c >= muT ? 1 : Math.exp(-((c - muT) ** 2) / (2 * (varT / 4)))))
            next.confidenceMean = muT
            next.confidenceVariance = varT
          }
          const target = fromStorage(
            Float64Array.from(targets, (v, j) => v * mask[Math.floor(j / K)]),
            [nB, K],
            'float64',
          )
          unsupervised = (p) => crossEntropy(model.apply(p, strongX), target)
          break
        }
      }

      const sup = supervised
      const uns = unsupervised
      const objective = (p: Params): Value => (uns && w > 0 ? add(sup(p), mul(uns(p), w)) : sup(p))
      const { value, grad: g } = valueAndGrad(objective)(params)
      const loss = item(value)
      const supervisedLoss = item(sup(params))
      const unsupervisedLoss = uns ? item(uns(params)) : 0
      const { updates, state: opt } = rule.update(g, state.optimizer, params)
      const newParams = applyUpdates(params, updates) as Params
      let teacher = state.teacher
      if (method.kind === 'mean-teacher' && teacher) {
        const decay = method.decay ?? 0.99
        teacher = treeMap((a, b) => add(mul(a, decay), mul(b, 1 - decay)), teacher, newParams)
      }
      const fullMask = Float64Array.from(state.mask)
      const fullTargets = Float64Array.from(state.targets)
      const fullPseudo = Int32Array.from(state.pseudo)
      const { cls } = topOf(targets, K)
      let used = 0
      let right = 0
      for (let r = 0; r < nB; r++) {
        const i = rows[r]
        fullMask[i] = mask[r]
        for (let k = 0; k < K; k++) fullTargets[i * K + k] = targets[r * K + k]
        fullPseudo[i] = hasTarget && (method.kind !== 'temporal-ensembling' || mask[r] > 0) ? cls[r] : -1
        used += mask[r]
        if (truth && cls[r] === truth[i]) right += mask[r]
      }
      return {
        ...state,
        ...next,
        t: t + 1,
        params: newParams,
        optimizer: opt,
        teacher,
        loss,
        supervisedLoss,
        unsupervisedLoss,
        weight: w,
        mask: fullMask,
        targets: fullTargets,
        pseudo: fullPseudo,
        maskRate: used / nB,
        pseudoAccuracy: truth && used > 0 ? right / used : NaN,
        thresholds,
        labelledKept,
        diverged: !Number.isFinite(loss),
      }
    },
    done: (s) => (s.diverged ? 'diverged' : undefined),
  }
}
