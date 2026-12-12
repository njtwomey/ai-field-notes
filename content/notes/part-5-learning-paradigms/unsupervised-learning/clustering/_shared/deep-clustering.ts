/**
 * Deep embedded clustering (DEC; Xie, Girshick and Farhadi 2016) and its reconstruction-regularised variant (IDEC; Guo et
 * al. 2017) on small problems, composed from engine calls. It stands in for a missing omai-engine method
 * (`deepEmbeddedClustering`, sketched in OMAI_ENGINE_GAPS.md under clustering-2).
 *
 * Two data sets: 300 images of the handwritten digits 0 to 4 (`digits`, 64 pixels scaled to [0, 1]), and two moons
 * placed in ten dimensions by a random orthonormal map with Gaussian noise in all ten. An autoencoder (`mlp`
 * d → 32 → 2 and 2 → 32 → d, ReLU) is pretrained on reconstruction with Adam; k-means (`kMeans`, 10 restarts) on the
 * two-dimensional codes gives the starting centres. DEC then trains the encoder and the centres together on
 * KL(P ‖ Q), where Q holds Student-t soft assignments of codes to centres and P is Q sharpened (raised to a power,
 * divided by cluster frequency, renormalised), recomputed every `TARGET_EVERY` steps. With `gamma` > 0 the decoder's
 * reconstruction error is added (IDEC).
 */
import { valueAndGrad } from 'omai-engine/autodiff'
import { kMeans } from 'omai-engine/cluster'
import { generate } from 'omai-engine/data'
import { digits, moons } from 'omai-engine/datasets'
import { adjustedRandScore } from 'omai-engine/metrics'
import { functional, mlp, type Params } from 'omai-engine/nn'
import { qr } from 'omai-engine/numerics/linalg'
import { adam, applyUpdates } from 'omai-engine/optim'
import { foldIn, keyFromPath, normal } from 'omai-engine/random'
import {
  add,
  div,
  log,
  matmul,
  mean,
  mul,
  square,
  sub,
  sum,
  tensor,
  toArray,
  transpose,
  type Value,
} from 'omai-engine/tensor'

/** The digit classes kept (0 to 4) and how many images. */
export const DIGIT_CLASSES = 5
export const DIGIT_POINTS = 300
/** Points and observed dimension of the moons. */
export const MOON_POINTS = 300
const MOON_DIM = 10
/** The code dimension and the hidden width of the autoencoder. */
const CODE = 2
const HIDDEN = 32
/** Autoencoder pretraining steps (full batch). */
export const PRETRAIN = 400
/** The Adam learning rate of the pretraining. */
const PRE_RATE = 0.003
/** DEC steps between recomputations of the target distribution P. */
export const TARGET_EVERY = 10
/** DEC steps between recorded checkpoints. */
export const RECORD_EVERY = 5

export type DecDataset = 'digits' | 'moons'

/** The input of {@link decRun}. */
export interface DecInput {
  readonly dataset: DecDataset
  /** DEC (or IDEC) steps after pretraining. */
  readonly steps: number
  readonly learningRate: number
  /** The exponent that sharpens Q into the target P (2 in DEC). */
  readonly power: number
  /** Divide by the cluster frequency f_j in the target (DEC's balance term). */
  readonly balance: boolean
  /** The weight of the reconstruction term (0: DEC; IDEC uses 0.1). */
  readonly gamma: number
  /** The moons only: the standard deviation of the noise in each of the ten observed coordinates. */
  readonly noise: number
  readonly seed: number
}

/** One recorded DEC step. */
export interface DecCheckpoint {
  readonly step: number
  /** The codes, as two coordinate columns. */
  readonly z1: number[]
  readonly z2: number[]
  /** The centres in code space. */
  readonly centres: number[][]
  /** The most probable cluster of each point under Q. */
  readonly labels: number[]
  /** The mean over points of the largest soft assignment, max_j q_ij. */
  readonly confidence: number
  /** Points per cluster under the labels. */
  readonly sizes: number[]
  /** Adjusted Rand index of the labels against the true clusters. */
  readonly ari: number
  /** KL(P ‖ Q) at the current target. */
  readonly kl: number
}

export interface DecResult {
  readonly input: DecInput
  readonly truth: number[]
  readonly clusters: number
  /** Adjusted Rand index of k-means on the observed coordinates (the baseline without learned codes). */
  readonly rawAri: number
  readonly checkpoints: DecCheckpoint[]
}

/** The first `DIGIT_POINTS` images of the digits 0 to 4, pixels scaled to [0, 1]. */
function digitData() {
  const d = digits()
  const x = toArray(d.x) as number[][]
  const y = Array.from(toArray(d.y) as number[], Number)
  const keep = y.flatMap((v, i) => (v < DIGIT_CLASSES ? [i] : [])).slice(0, DIGIT_POINTS)
  return { x: keep.map((i) => x[i].map((v) => v / 16)), y: keep.map((i) => y[i]), k: DIGIT_CLASSES }
}

/** Two moons, standardised, placed in ten dimensions by a random orthonormal map, with noise in all ten. */
function moonData(noise: number, seed: number) {
  const { data } = generate(moons, {
    key: keyFromPath(seed, 31),
    knobs: { n: MOON_POINTS, noise: 0.08, shuffle: false },
  })
  const z = toArray(data.x) as number[][]
  const y = Array.from(toArray(data.y) as number[], Number)
  const m = [0, 1].map((c) => z.reduce((s, r) => s + r[c], 0) / z.length)
  const sd = Math.sqrt(z.reduce((s, r) => s + (r[0] - m[0]) ** 2 + (r[1] - m[1]) ** 2, 0) / (2 * z.length))
  const basis = toArray(qr(normal(keyFromPath(seed, 32), [MOON_DIM, CODE])).q) as number[][]
  const eps = toArray(normal(keyFromPath(seed, 33), [z.length, MOON_DIM])) as number[][]
  const x = z.map((r, i) =>
    basis.map((b, d) => (b[0] * (r[0] - m[0])) / sd + (b[1] * (r[1] - m[1])) / sd + noise * eps[i][d]),
  )
  return { x, y, k: 2 }
}

/** The observed points, their true groups and the number of clusters. */
export function decData(dataset: DecDataset, noise: number, seed: number) {
  return dataset === 'digits' ? digitData() : moonData(noise, seed)
}

/** Student-t soft assignments q_ij ∝ (1 + ‖z_i − μ_j‖²)⁻¹ (one degree of freedom), rows summing to 1. */
function softAssign(z: Value, centres: Value): Value {
  const d2 = add(
    sub(sum(square(z), -1, true), mul(2, matmul(z, transpose(centres)))),
    transpose(sum(square(centres), -1, true)),
  )
  const kernel = div(1, add(1, d2))
  return div(kernel, sum(kernel, -1, true))
}

/** The target P: q_ij^power / f_j with f_j = Σ_i q_ij (or f_j = 1 without the balance term), rows renormalised. */
export function targetOf(q: number[][], power: number, balance = true): number[][] {
  const f = q[0].map((_, j) => (balance ? q.reduce((s, r) => s + r[j], 0) : 1))
  return q.map((r) => {
    const w = r.map((v, j) => v ** power / f[j])
    const total = w.reduce((a, b) => a + b, 0)
    return w.map((v) => v / total)
  })
}

const argmax = (r: number[]) => r.indexOf(Math.max(...r))

/** Pretrain the autoencoder, start the centres with k-means and run DEC, recording checkpoints. */
export function decRun(input: DecInput, progress: (fraction: number) => void = () => {}): DecResult {
  const { x, y, k } = decData(input.dataset, input.noise, input.seed)
  const root = keyFromPath(input.seed, 34)
  const dim = x[0].length
  const encoder = functional(mlp([dim, HIDDEN, CODE]))
  const decoder = functional(mlp([CODE, HIDDEN, dim]))
  const X = tensor(x)
  const rawAri = adjustedRandScore(
    y,
    kMeans.with({ nClusters: k, nInit: 10 }).fit({ x }, { key: foldIn(root, 9), explain: false }).params.labels,
  ).estimate.value

  // Autoencoder pretraining on squared reconstruction error.
  type AeParams = { encoder: Params; decoder: Params }
  let ae: AeParams = { encoder: encoder.init(foldIn(root, 1)), decoder: decoder.init(foldIn(root, 2)) }
  const reconstruction = (p: AeParams) => mean(square(sub(decoder.apply(p.decoder, encoder.apply(p.encoder, X)), X)))
  const pre = adam({ learningRate: PRE_RATE })
  let preState = pre.init(ae)
  for (let t = 0; t < PRETRAIN; t++) {
    const { grad } = valueAndGrad((p: unknown) => reconstruction(p as AeParams))(ae)
    const u = pre.update(grad, preState, ae)
    preState = u.state
    ae = applyUpdates(ae, u.updates) as AeParams
    if (t % 30 === 0) progress((0.4 * t) / PRETRAIN)
  }

  // Starting centres: k-means on the codes.
  const codes0 = toArray(encoder.apply(ae.encoder, X)) as number[][]
  const start = kMeans.with({ nClusters: k, nInit: 10 }).fit({ x: codes0 }, { key: foldIn(root, 3), explain: false })
  type DecParams = { encoder: Params; decoder: Params; centres: Value }
  let params: DecParams = { encoder: ae.encoder, decoder: ae.decoder, centres: tensor(start.params.centres) }

  const checkpoints: DecCheckpoint[] = []
  let target = tensor([[0]])
  const objective = (p: DecParams): Value => {
    const z = encoder.apply(p.encoder, X)
    const q = softAssign(z, p.centres)
    // KL(P ‖ Q) per point: Σ_j p_ij (log p_ij − log q_ij), averaged over points.
    const kl = mean(sum(mul(target, sub(log(add(target, 1e-12)), log(add(q, 1e-12)))), -1))
    if (input.gamma <= 0) return kl
    return add(kl, mul(input.gamma, mean(square(sub(decoder.apply(p.decoder, z), X)))))
  }
  const record = (step: number) => {
    const z = encoder.apply(params.encoder, X)
    const q = toArray(softAssign(z, params.centres)) as number[][]
    const zs = toArray(z) as number[][]
    const p = toArray(target) as number[][]
    const labels = q.map(argmax)
    const kl =
      p.length === q.length
        ? p.reduce((s, r, i) => s + r.reduce((a, v, j) => a + (v > 0 ? v * Math.log(v / q[i][j]) : 0), 0), 0) / q.length
        : NaN
    checkpoints.push({
      step,
      z1: zs.map((r) => r[0]),
      z2: zs.map((r) => r[1]),
      centres: toArray(params.centres) as number[][],
      labels,
      sizes: Array.from({ length: k }, (_, j) => labels.filter((l) => l === j).length),
      confidence: q.reduce((s, r) => s + Math.max(...r), 0) / q.length,
      ari: adjustedRandScore(y, labels).estimate.value,
      kl,
    })
  }
  const opt = adam({ learningRate: input.learningRate })
  let state = opt.init(params)
  for (let t = 0; t <= input.steps; t++) {
    if (t % TARGET_EVERY === 0) {
      const q = toArray(softAssign(encoder.apply(params.encoder, X), params.centres)) as number[][]
      target = tensor(targetOf(q, input.power, input.balance))
    }
    if (t % RECORD_EVERY === 0) record(t)
    if (t === input.steps) break
    const { grad } = valueAndGrad((p: unknown) => objective(p as DecParams))(params)
    const u = opt.update(grad, state, params)
    state = u.state
    params = applyUpdates(params, u.updates) as DecParams
    if (t % 10 === 0) progress(0.4 + (0.6 * t) / input.steps)
  }
  return { input, truth: y, clusters: k, rawAri, checkpoints }
}
