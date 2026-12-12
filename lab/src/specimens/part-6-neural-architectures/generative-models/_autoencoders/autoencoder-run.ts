/**
 * The autoencoder showcase's training run, composed from omai-engine calls (a lab copy of the site's chapter run,
 * without the RQ-VAE, with a Bernoulli likelihood for binary images and the decoded code grid): encoder and decoder are
 * omai `mlp`s (ReLU, 64 → 64) used through `functional`, every step is one Adam update (`adam` after
 * `clipByGlobalNorm(10)`, `applyUpdates`) of the gradient (`valueAndGrad`) of a minibatch loss, and the minibatches
 * are consecutive slices of a fresh `permutation` of the rows each epoch.
 *
 * - `autoencoder`: the code is the encoder's output.
 * - `vae` / `cvae`: the encoder outputs the mean and log-variance of q(z | x); z = μ + σ ε; the regulariser is the KL
 *   divergence to N(0, I) per row, weighted by β (`cvae`: encoder and decoder also read the one-hot label).
 * - `vqvae`: `vectorQuantise` (straight-through, codebook and commitment terms, the commitment weighted by β).
 *
 * The reconstruction term is the squared error over 2σ² (Gaussian, σ = 0.1) or the binary cross-entropy of the
 * decoder's logits (Bernoulli); all terms are means over rows of sums over coordinates. Plain arrays only, so the run
 * crosses from the worker as it is.
 */
import { valueAndGrad } from 'omai-engine/autodiff'
import { generate } from 'omai-engine/data'
import { digitFont, gaussianRing, moons, spirals } from 'omai-engine/datasets'
import { binaryCrossEntropyWithLogits, vectorQuantise } from 'omai-engine/losses'
import { functional, mlp, type Params } from 'omai-engine/nn'
import { adam, applyUpdates, chain, clipByGlobalNorm } from 'omai-engine/optim'
import {
  foldIn,
  Generator as RandomGenerator,
  keyFromPath,
  normal,
  permutation,
  uniform,
  type Key,
} from 'omai-engine/random'
import {
  add,
  concat,
  exp,
  item,
  mean,
  mul,
  oneHot,
  sigmoid,
  slice,
  sqrt,
  square,
  stopGradient,
  sub,
  sum,
  take,
  tensor,
  toArray,
  toFlat,
  type Value,
} from 'omai-engine/tensor'

export type AutoencoderKind = 'autoencoder' | 'vae' | 'cvae' | 'vqvae'
export type AutoencoderData = 'moons' | 'spirals' | 'ring' | 'digits'

/** What one run needs (plain data, so it crosses to the worker). */
export interface AutoencoderInput {
  readonly data: AutoencoderData
  readonly kind: AutoencoderKind
  readonly latent: number
  /** KL weight (VAE) or commitment weight (VQ-VAE). */
  readonly beta: number
  readonly codes: number
  readonly steps: number
  readonly stepSize: number
  readonly seed: number
}

export interface AutoencoderCheckpoint {
  readonly step: number
  /** Encoder outputs (the means for a VAE) of every training row, [n][L]. */
  readonly codes: number[][]
  /** Reconstructions of the first rows (pixel probabilities for images), [m][p]. */
  readonly reconstructions: number[][]
  /** Decoded prior samples, [s][p]. */
  readonly samples: number[][]
  /** The codebook [K][L] (VQ-VAE), or null. */
  readonly codebook: number[][] | null
  /** Codewords in use (VQ-VAE). */
  readonly used: number
  /** The decoder over a grid of codes on [−3, 3]² (2-d code, points, not the CVAE), or null. */
  readonly grid: number[][] | null
}

export interface AutoencoderHistory {
  readonly step: number[]
  readonly reconstruction: number[]
  readonly regulariser: number[]
}

export interface AutoencoderRun {
  readonly input: AutoencoderInput
  /** The data dimension p and the code dimension L. */
  readonly dimension: number
  readonly latent: number
  readonly images: boolean
  readonly data: number[][]
  readonly labels: number[]
  readonly history: AutoencoderHistory
  readonly checkpoints: AutoencoderCheckpoint[]
  readonly diverged: boolean
}

const HIDDEN = [64, 64]
const SD = 0.1
const BATCH = 64
const CHECKPOINTS = 30
const PIXELS = 35

/** The training rows and labels: 600 points of a 2-d set, or 40 noisy copies of each 5 × 7 digit (pixels flipped 3%). */
export function autoencoderData(name: AutoencoderData, seed: number): { x: number[][]; y: number[] } {
  const key = keyFromPath(seed, 'lab-autoencoder-data', name)
  if (name === 'digits') {
    const font = toFlat(digitFont())
    const x: number[][] = []
    const y: number[] = []
    for (let d = 0; d < 10; d++)
      for (let k = 0; k < 40; k++) {
        const u = toFlat(new RandomGenerator(foldIn(foldIn(key, d), k)).uniform([PIXELS]))
        x.push(
          Array.from({ length: PIXELS }, (_, p) => {
            const v = font[d * PIXELS + p] ?? 0
            return (u[p] ?? 1) < 0.03 ? 1 - v : v
          }),
        )
        y.push(d)
      }
    return { x, y }
  }
  const d =
    name === 'moons'
      ? generate(moons, { knobs: { n: 600, noise: 0.06, spacing: 'random' }, key })
      : name === 'spirals'
        ? generate(spirals, { knobs: { n: 600, arms: 2, noise: 0.03 }, key })
        : generate(gaussianRing, { knobs: { n: 600 }, key })
  return { x: toArray(d.data.x) as number[][], y: toFlat(d.data.y).map((v) => Math.round(v)) }
}

interface Net {
  readonly apply: (p: Params, x: Value) => Value
  readonly init: (key: Key) => Params
}

const net = (widths: readonly number[]): Net => {
  const f = functional(mlp(widths))
  return { apply: (p, x) => f.apply(p, x) as Value, init: (k) => f.init(k) }
}

const rowsOf = (v: Value): number[][] => toArray(stopGradient(v)) as number[][]

/** Train an autoencoder of any kind; yields the share done and returns the run with its history and checkpoints. */
export function* autoencoderRun(input: AutoencoderInput): Generator<number, AutoencoderRun> {
  const { kind, latent: L, beta, codes: K, steps, seed } = input
  const images = input.data === 'digits'
  const data = autoencoderData(input.data, seed)
  const n = data.x.length
  const p = data.x[0]?.length ?? 2
  const B = Math.min(BATCH, n)
  const shown = images ? 24 : n
  const samplesN = images ? 30 : 400
  const gridN = images ? 0 : 15
  const yInt = data.y
  const classes = kind === 'cvae' ? Math.max(...yInt) + 1 : 0
  const X = tensor(data.x)
  const labels = classes > 0 ? (oneHot(yInt, classes) as Value) : null
  const root = keyFromPath(seed, 'lab-autoencoder-run')
  const variational = kind === 'vae' || kind === 'cvae'

  const encoder = net([p + classes, ...HIDDEN, variational ? 2 * L : L])
  const decoder = net([L + classes, ...[...HIDDEN].reverse(), p])
  const withLabels = (v: Value, lab: Value | null) => (lab ? concat([v, lab], 1) : v)

  type P = { encoder: Params; decoder: Params; codebook: Value }
  const encode = (q: P, x: Value, lab: Value | null) => encoder.apply(q.encoder, withLabels(x, lab))
  const decodeRaw = (q: P, z: Value, lab: Value | null) => decoder.apply(q.decoder, withLabels(z, lab))
  // What the decoder means: the point itself (Gaussian), or pixel probabilities from its logits (Bernoulli).
  const decode = (q: P, z: Value, lab: Value | null) => (images ? sigmoid(decodeRaw(q, z, lab)) : decodeRaw(q, z, lab))

  /** The loss of a batch and its parts. */
  const lossParts = (q: P, x: Value, lab: Value | null, epsKey: Key) => {
    const rows = x.shape[0] ?? 1
    const h = encode(q, x, lab)
    let z: Value
    let regulariser: Value = tensor(0)
    if (variational) {
      const mu = slice(h, [0, 0], [rows, L])
      const logVar = slice(h, [0, L], [rows, 2 * L])
      z = add(mu, mul(exp(mul(logVar, 0.5)), normal(epsKey, [rows, L])))
      regulariser = mul(sum(sub(add(square(mu), exp(logVar)), add(logVar, 1))), 0.5 / rows)
    } else if (kind === 'vqvae') {
      const vq = vectorQuantise(h, q.codebook, { beta })
      z = vq.quantised
      // vectorQuantise's terms are means over all coordinates; L times that is the mean over rows of the row sums.
      regulariser = mul(vq.loss, L)
    } else z = h
    const out = decodeRaw(q, z, lab)
    const reconstruction = images
      ? mul(binaryCrossEntropyWithLogits(out, x, { reduction: 'sum' }), 1 / rows)
      : mul(sum(square(sub(out, x))), 0.5 / (rows * SD * SD))
    const loss = add(reconstruction, mul(regulariser, variational ? beta : 1))
    return { loss, reconstruction, regulariser }
  }

  // Parameters: both networks, and the VQ-VAE's codebook from N(0, 1).
  let params: P = {
    encoder: encoder.init(foldIn(root, 0)),
    decoder: decoder.init(foldIn(root, 1)),
    codebook: normal(foldIn(root, 2), [K, L]),
  }
  const optimiser = chain(clipByGlobalNorm(10), adam({ learningRate: input.stepSize }))
  let optState = optimiser.init(params)

  const history: AutoencoderHistory = { step: [], reconstruction: [], regulariser: [] }
  const record = (t: number, q: P) => {
    const parts = lossParts(q, X, labels, foldIn(root, 4))
    history.step.push(t)
    history.reconstruction.push(item(parts.reconstruction))
    history.regulariser.push(item(parts.regulariser))
  }

  const m = Math.min(shown, n)
  const head = (v: Value) => slice(v, [0, 0], [m, v.shape[1] ?? L])
  const prior = normal(foldIn(root, 5), [samplesN, L])
  // The CVAE's samples take each label in turn (one row of tiles per label for the digits).
  const priorLabels = Array.from({ length: samplesN }, (_, i) =>
    classes > 0 ? Math.floor((i * classes) / samplesN) : 0,
  )
  const priorCodes = Array.from(toFlat(uniform(foldIn(root, 6), [samplesN])), (u) => Math.min(K - 1, Math.floor(u * K)))
  const gridAxis = Array.from({ length: gridN }, (_, i) => -3 + (6 * i) / Math.max(1, gridN - 1))
  const gridCodes =
    L === 2 && gridN > 0 && kind !== 'cvae' ? tensor(gridAxis.flatMap((b) => gridAxis.map((a) => [a, b]))) : null

  const checkpoint = (t: number, q: P): AutoencoderCheckpoint => {
    const h = stopGradient(encode(q, X, labels))
    const mu = variational ? slice(h, [0, 0], [n, L]) : h
    const labelRows = (rows: readonly number[]) => (classes > 0 ? (oneHot([...rows], classes) as Value) : null)
    let zRecon: Value = head(mu)
    let used = 0
    const book = rowsOf(q.codebook)
    if (kind === 'vqvae') {
      const vq = vectorQuantise(mu, q.codebook)
      used = new Set(Array.from(toFlat(vq.indices), Number)).size
      zRecon = head(stopGradient(vq.quantised))
    }
    let sampleZ: Value = prior
    if (kind === 'vqvae') sampleZ = tensor(priorCodes.map((c) => book[c] ?? new Array<number>(L).fill(0)))
    else if (kind === 'autoencoder') {
      // A plain autoencoder has no prior: draw from a Gaussian with the codes' mean and per-coordinate spread.
      const centre = mean(mu, 0)
      const spread = mean(square(sub(mu, centre)), 0)
      sampleZ = add(centre, mul(prior, sqrt(spread)))
    }
    return {
      step: t,
      codes: rowsOf(mu),
      reconstructions: rowsOf(decode(q, zRecon, labelRows(yInt.slice(0, m)))),
      samples: rowsOf(decode(q, sampleZ, labelRows(priorLabels))),
      codebook: kind === 'vqvae' ? book : null,
      used,
      grid: gridCodes ? rowsOf(decode(q, gridCodes, null)) : null,
    }
  }

  const every = Math.max(1, Math.round(steps / CHECKPOINTS))
  const recordEvery = Math.max(1, Math.floor(steps / 200))
  const perEpoch = Math.ceil(n / B)
  let order: number[] = []
  const checkpoints: AutoencoderCheckpoint[] = []
  record(0, params)
  checkpoints.push(checkpoint(0, params))
  yield 0
  let diverged = false
  for (let t = 0; t < steps; t++) {
    const j = t % perEpoch
    if (j === 0) order = toFlat(permutation(foldIn(foldIn(root, 8), t / perEpoch), n))
    const idx = order.slice(j * B, Math.min(n, (j + 1) * B))
    const xb = take(X, idx)
    const lb = labels ? take(labels, idx) : null
    const stepKey = foldIn(foldIn(root, 9), t)
    const { value, grad } = valueAndGrad((q: P) => lossParts(q, xb, lb, stepKey).loss)(params)
    const { updates, state } = optimiser.update(grad, optState, params)
    params = applyUpdates(params, updates) as P
    optState = state
    const k = t + 1
    if (!Number.isFinite(item(value))) {
      diverged = true
      break
    }
    if (k % recordEvery === 0 || k === steps) record(k, params)
    if (k % every === 0 || k === steps) {
      checkpoints.push(checkpoint(k, params))
      yield k / steps
    }
  }
  return {
    input,
    dimension: p,
    latent: L,
    images,
    data: data.x,
    labels: yInt,
    history,
    checkpoints,
    diverged,
  }
}
