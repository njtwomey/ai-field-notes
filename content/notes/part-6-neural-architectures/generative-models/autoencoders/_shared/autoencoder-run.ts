/**
 * Training runs of the small autoencoders in this chapter, composed from engine calls: encoder and decoder are omai
 * `mlp`s (ReLU, two hidden layers by default) used through `functional`, every step is one Adam update
 * (`adam` after `clipByGlobalNorm(10)`, `applyUpdates`) of the gradient (`valueAndGrad`) of a minibatch loss, and
 * the minibatches are consecutive slices of a fresh `permutation` of the rows each epoch.
 *
 * - `autoencoder`: the code is the encoder's output.
 * - `vae` / `cvae`: the encoder outputs the mean and log-variance of q(z | x); z = μ + σ ε; the regulariser is the KL
 *   divergence to N(0, I) per row, weighted by β (`cvae`: encoder and decoder also read the one-hot label). Two options
 *   fight posterior collapse: `klWarmup` ramps the weight linearly from 0 to β over that many steps (KL annealing), and
 *   `freeBits` replaces each latent dimension's batch-mean KL by max(KL_j, τ) (Kingma et al., 2016). The history
 *   then also records the KL of each latent dimension.
 * - `vqvae`: `vectorQuantise` (straight-through, codebook and commitment terms, the commitment weighted by β). With
 *   `codebookUpdate: 'ema'` the codebook term is dropped and, after every Adam step, `vqEmaUpdate` moves each code to
 *   the exponential moving average of the encoder outputs assigned to it in the batch.
 * - `rqvae`: D stages of `vectorQuantise` on the residuals, one codebook each; the decoder reads
 *   z_e + sg(ẑ − z_e); the regulariser is Σ_d codebook term + β Σ_d ‖z_e − sg(ẑ⁽ᵈ⁾)‖² (Lee et al., 2022).
 *
 * The reconstruction term is the squared error over 2σ². All terms are means over rows of sums over coordinates.
 * Checkpoints record the codes, reconstructions and decoded prior samples (and the codebooks and codes of the
 * quantised kinds, and the codes of optional `probe` rows); the history records the loss parts on the whole training set about 200 times.
 */
import { valueAndGrad } from 'omai-engine/autodiff'
import { vectorQuantise, vqEmaUpdate, type VqEmaState } from 'omai-engine/losses'
import { functional, klWarmup, mlp, type Params } from 'omai-engine/nn'
import { adam, applyUpdates, chain, clipByGlobalNorm } from 'omai-engine/optim'
import { foldIn, keyFromPath, normal, permutation, uniform } from 'omai-engine/random'
import {
  add,
  concat,
  exp,
  item,
  maximum,
  mean,
  mul,
  oneHot,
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
import { codePrefixTree, residualQuantiser, type CodeNode } from './residual-quantiser'

export type AutoencoderKind = 'autoencoder' | 'vae' | 'cvae' | 'vqvae' | 'rqvae'

export interface AutoencoderRunOptions {
  readonly kind: AutoencoderKind
  readonly latent?: number
  readonly hidden?: readonly number[]
  /** Codewords per codebook (quantised kinds; default 16). */
  readonly codes?: number
  /** VQ-VAE: train the codebook by its loss term (default) or by the exponential-moving-average update. */
  readonly codebookUpdate?: 'loss' | 'ema'
  /** VQ-VAE with the EMA update: the decay of the running counts and sums (default 0.99). */
  readonly emaDecay?: number
  /** Stages of an RQ-VAE (default 4). */
  readonly depth?: number
  /** KL weight (VAE) or commitment weight (quantised kinds; default 0.25, else 1). */
  readonly beta?: number
  /** σ of the Gaussian likelihood (default 0.1). */
  readonly observationSd?: number
  /** VAE: steps over which the KL weight rises linearly from 0 to β (default 0, no annealing). */
  readonly klWarmup?: number
  /** VAE: free bits τ, the nats per latent dimension below which its KL is not penalised (default 0). */
  readonly freeBits?: number
  readonly steps?: number
  readonly stepSize?: number
  readonly batchSize?: number
  /** About how many checkpoints over the run (default 30). */
  readonly checkpoints?: number
  /** Rows of the training set whose codes and reconstructions each checkpoint keeps (default 200). */
  readonly shown?: number
  /** Decoded prior samples per checkpoint (default 400). */
  readonly samples?: number
  /** Extra rows, not trained on, whose codes (encoder means) every checkpoint records (not for a CVAE). */
  readonly probe?: readonly (readonly number[])[]
  readonly seed?: number
}

export interface AutoencoderCheckpoint {
  readonly step: number
  /** Encoder outputs (the means for a VAE) of every training row, n × L row-major. */
  readonly codes: number[]
  /** Codes of the `probe` rows, row-major (empty without a probe). */
  readonly probeCodes: number[]
  /** Reconstructions of the first `shown` rows, from their (quantised) codes, row-major. */
  readonly reconstructions: number[]
  /** Decoded prior samples, row-major. */
  readonly samples: number[]
  /** A sample's class (CVAE), codeword (VQ-VAE), stage-1 codeword (RQ-VAE), else −1. */
  readonly sampleLabels: number[]
  /** The codebooks, stacked (B K) × L row-major, or null. */
  readonly codebook: number[] | null
  /** Codewords in use (summed over stages for an RQ-VAE). */
  readonly used: number
  /** RQ-VAE: every row's code, n × D row-major. */
  readonly stageCodes: number[] | null
  /** RQ-VAE: reconstructions of the first `shown` rows from their first d stages, for d = 1, …, D. */
  readonly partialReconstructions: number[][] | null
  readonly usedByStage: number[] | null
  readonly uniqueCodes: number
  readonly codeTree: CodeNode[] | null
}

export interface AutoencoderHistory {
  readonly step: number[]
  readonly reconstruction: number[]
  readonly regulariser: number[]
  readonly total: number[]
  /** RQ-VAE: mean ‖z_e − ẑ⁽ᵈ⁾‖² after each stage. */
  readonly stageError: number[][]
  /** VAE and CVAE: the mean KL of each latent dimension over the training set, at each recorded step. */
  readonly klPerDim: number[][]
}

export interface AutoencoderRun {
  readonly kind: AutoencoderKind
  readonly steps: number
  /** The training rows, n × 2 row-major, and their labels. */
  readonly data: number[]
  readonly labels: number[]
  readonly history: AutoencoderHistory
  readonly checkpoints: AutoencoderCheckpoint[]
  readonly diverged: boolean
}

interface Net {
  readonly apply: (p: Params, x: Value) => Value
  readonly init: (key: ReturnType<typeof keyFromPath>) => Params
}

const net = (widths: readonly number[]): Net => {
  const f = functional(mlp(widths))
  return { apply: (p, x) => f.apply(p, x) as Value, init: (k) => f.init(k) }
}

const scalar = (v: Value): number => item(v)
const flat = (v: Value): number[] => Array.from(toFlat(stopGradient(v)))

/**
 * Train an autoencoder of any kind and record its history and checkpoints.
 *
 * @param data - The rows (n × p) and, for a CVAE, their labels 0, …, C − 1.
 * @param options - The model, the optimisation and what to record.
 * @param progress - Called with the fraction of steps done.
 * @returns The run.
 */
export function autoencoderRun(
  data: { readonly x: readonly (readonly number[])[]; readonly y?: readonly number[] },
  options: AutoencoderRunOptions,
  progress: (fraction: number) => void = () => {},
): AutoencoderRun {
  const { kind } = options
  const quantised = kind === 'vqvae' || kind === 'rqvae'
  const L = options.latent ?? 2
  const hidden = options.hidden ?? [64, 64]
  const K = options.codes ?? 16
  const D = kind === 'rqvae' ? (options.depth ?? 4) : 1
  const beta = options.beta ?? (quantised ? 0.25 : 1)
  const sd = options.observationSd ?? 0.1
  const steps = options.steps ?? 2000
  const seed = options.seed ?? 0
  const shown = options.shown ?? 200
  const samplesN = options.samples ?? 400
  const n = data.x.length
  const p = data.x[0]?.length ?? 2
  const B = Math.min(options.batchSize ?? 64, n)
  const yInt = data.y ? data.y.map((v) => Math.round(v)) : new Array<number>(n).fill(0)
  const classes = kind === 'cvae' ? Math.max(...yInt) + 1 : 0
  const X = tensor(data.x.map((r) => [...r]))
  const probeX =
    options.probe && options.probe.length > 0 && kind !== 'cvae' ? tensor(options.probe.map((r) => [...r])) : null
  const labels = classes > 0 ? (oneHot(yInt, classes) as Value) : null
  const root = keyFromPath(0, 'autoencoder-run', seed)
  const variational = kind === 'vae' || kind === 'cvae'
  const ema = kind === 'vqvae' && options.codebookUpdate === 'ema'
  const emaDecay = options.emaDecay ?? 0.99
  const warmup = Math.max(0, options.klWarmup ?? 0)
  const freeBits = Math.max(0, options.freeBits ?? 0)
  /** The KL weight at step t: β, reached linearly over the warm-up. */
  const ramp = warmup > 0 ? klWarmup(warmup) : () => 1
  const klWeight = (t: number) => beta * ramp(t)

  const encoder = net([p + classes, ...hidden, variational ? 2 * L : L])
  const decoder = net([L + classes, ...[...hidden].reverse(), p])
  const withLabels = (v: Value, lab: Value | null) => (lab ? concat([v, lab], 1) : v)

  type P = { encoder: Params; decoder: Params; codebook: Value }
  const encode = (q: P, x: Value, lab: Value | null) => encoder.apply(q.encoder, withLabels(x, lab))
  const decode = (q: P, z: Value, lab: Value | null) => decoder.apply(q.decoder, withLabels(z, lab))
  const stageBook = (book: Value, d: number) => slice(book, [d * K, 0], [(d + 1) * K, L])
  const rowMeanSum = (v: Value) => mean(sum(v, 1))

  /** Greedy residual quantisation of z_e through the stages: codes, the quantised latent and its partial sums. */
  const quantise = (book: Value, ze: Value, withCodes = true) => {
    const nRows = ze.shape[0] ?? 0
    let residual = stopGradient(ze)
    let partial: Value = mul(residual, 0)
    const partials: Value[] = []
    const codes: number[][] = Array.from({ length: nRows }, () => [])
    let codebookTerm: Value = tensor(0)
    for (let d = 0; d < D; d++) {
      const vq = vectorQuantise(residual, stageBook(book, d), { beta: 0 })
      // vectorQuantise's terms are means over all coordinates; L times that is the mean over rows of the row sums.
      codebookTerm = add(codebookTerm, mul(vq.codebookLoss, L))
      const e = stopGradient(vq.quantised)
      if (withCodes) {
        // Read the indices only outside a gradient: inside one they are traced values.
        const idx = toFlat(vq.indices)
        for (let i = 0; i < nRows; i++) codes[i]?.push(Number(idx[i]))
      }
      partial = add(partial, e)
      partials.push(partial)
      residual = sub(residual, e)
    }
    return { codes, quantised: partial, partials, codebookTerm }
  }

  /** The loss of a batch and its parts. */
  const lossParts = (q: P, x: Value, lab: Value | null, epsKey: ReturnType<typeof keyFromPath>, weight = beta) => {
    const rows = x.shape[0] ?? 1
    const h = encode(q, x, lab)
    let z: Value
    let regulariser: Value = tensor(0)
    let penalty: Value = tensor(0)
    let klDims: Value | null = null
    if (variational) {
      const mu = slice(h, [0, 0], [rows, L])
      const logVar = slice(h, [0, L], [rows, 2 * L])
      z = add(mu, mul(exp(mul(logVar, 0.5)), normal(epsKey, [rows, L])))
      // The batch-mean KL of each latent dimension [L]; the regulariser is their sum.
      klDims = mul(sum(sub(add(square(mu), exp(logVar)), add(logVar, 1)), 0), 0.5 / rows)
      regulariser = sum(klDims)
      penalty = freeBits > 0 ? sum(maximum(klDims, freeBits)) : regulariser
    } else if (kind === 'vqvae') {
      const vq = vectorQuantise(h, q.codebook, { beta, ema })
      z = vq.quantised
      regulariser = mul(vq.loss, L)
    } else if (kind === 'rqvae') {
      const rq = quantise(q.codebook, h, false)
      z = add(h, stopGradient(sub(rq.quantised, h)))
      let commitment: Value = tensor(0)
      for (const part of rq.partials) commitment = add(commitment, rowMeanSum(square(sub(h, part))))
      regulariser = add(rq.codebookTerm, mul(commitment, beta))
    } else z = h
    const out = decode(q, z, lab)
    const reconstruction = mul(sum(square(sub(out, x))), 0.5 / (rows * sd * sd))
    const loss = add(reconstruction, variational ? mul(penalty, weight) : regulariser)
    return { loss, reconstruction, regulariser, klDims }
  }

  // Parameters: both networks, and the codebooks of the quantised kinds from N(0, 1).
  let params: P = {
    encoder: encoder.init(foldIn(root, 0)),
    decoder: decoder.init(foldIn(root, 1)),
    codebook: normal(foldIn(root, 2), [D * K, L]),
  }
  if (kind === 'rqvae') {
    // An RQ-VAE starts its codebooks from residual k-means of the encoder's first outputs.
    const ze = toArray(stopGradient(encode(params, X, labels))) as number[][]
    const rq = residualQuantiser(ze, { levels: D, codewords: K, key: foldIn(root, 3) })
    params = { ...params, codebook: tensor(rq.codebooks.flat()) }
  }
  // The EMA codebook starts from the initial codes, each counted once.
  let emaState: VqEmaState | null = ema
    ? { counts: tensor(new Array<number>(K).fill(1)), sums: params.codebook, codebook: params.codebook }
    : null
  const optimiser = chain(clipByGlobalNorm(10), adam({ learningRate: options.stepSize ?? 2e-3 }))
  let optState = optimiser.init(params)

  const history: AutoencoderHistory = {
    step: [],
    reconstruction: [],
    regulariser: [],
    total: [],
    stageError: [],
    klPerDim: [],
  }
  const record = (t: number, q: P) => {
    const parts = lossParts(q, X, labels, foldIn(root, 4), klWeight(t))
    history.step.push(t)
    history.reconstruction.push(scalar(parts.reconstruction))
    history.regulariser.push(scalar(parts.regulariser))
    history.total.push(scalar(parts.loss))
    if (parts.klDims) history.klPerDim.push(flat(parts.klDims))
    if (kind === 'rqvae') {
      const ze = stopGradient(encode(q, X, labels))
      const rq = quantise(q.codebook, ze)
      history.stageError.push(rq.partials.map((part) => scalar(rowMeanSum(square(sub(ze, part))))))
    }
  }

  const m = Math.min(shown, n)
  const head = (v: Value) => slice(v, [0, 0], [m, v.shape[1] ?? L])
  const prior = normal(foldIn(root, 5), [samplesN, L])
  const priorLabels = Array.from({ length: samplesN }, (_, i) => (classes > 0 ? i % classes : -1))
  const draws = (k: number, count: number) =>
    Array.from(toFlat(uniform(foldIn(root, k), [count])), (u) => Math.min(K - 1, Math.floor(Number(u) * K)))
  const priorCodes = draws(6, samplesN)
  const priorStageCodes = kind === 'rqvae' ? draws(7, samplesN * D) : []
  const sumCodewords = (book: number[], codes: readonly number[], levels: number) => {
    const rowsN = Math.floor(codes.length / D)
    const out = new Array<number>(rowsN * L).fill(0)
    for (let i = 0; i < rowsN; i++)
      for (let d = 0; d < levels; d++) {
        const row = (kind === 'rqvae' ? d * K : 0) + (codes[i * D + d] ?? 0)
        for (let j = 0; j < L; j++) out[i * L + j] = (out[i * L + j] ?? 0) + (book[row * L + j] ?? 0)
      }
    return out
  }

  const checkpoint = (t: number, q: P): AutoencoderCheckpoint => {
    const h = stopGradient(encode(q, X, labels))
    const mu = variational ? slice(h, [0, 0], [n, L]) : h
    const codes = flat(mu)
    let probeCodes: number[] = []
    if (probeX) {
      const hp = stopGradient(encode(q, probeX, null))
      probeCodes = flat(variational ? slice(hp, [0, 0], [probeX.shape[0] ?? 0, L]) : hp)
    }
    const book = flat(q.codebook)
    const labelRows = (rows: readonly number[]) => (classes > 0 ? (oneHot([...rows], classes) as Value) : null)
    let zRecon: Value = head(mu)
    let used = 0
    let rqPart: Pick<
      AutoencoderCheckpoint,
      'stageCodes' | 'partialReconstructions' | 'usedByStage' | 'uniqueCodes' | 'codeTree'
    > = { stageCodes: null, partialReconstructions: null, usedByStage: null, uniqueCodes: 0, codeTree: null }
    if (kind === 'vqvae') {
      const vq = vectorQuantise(mu, q.codebook)
      used = new Set(Array.from(toFlat(vq.indices), Number)).size
      zRecon = head(stopGradient(vq.quantised))
    } else if (kind === 'rqvae') {
      const rq = quantise(q.codebook, mu)
      const stageCodes = rq.codes.flat()
      zRecon = head(rq.quantised)
      const usedByStage = Array.from({ length: D }, (_, d) => new Set(rq.codes.map((c) => c[d])).size)
      used = usedByStage.reduce((a, b) => a + b, 0)
      rqPart = {
        stageCodes,
        partialReconstructions: rq.partials.map((part) => flat(decode(q, head(part), null))),
        usedByStage,
        uniqueCodes: new Set(rq.codes.map((c) => c.join(','))).size,
        codeTree: codePrefixTree(stageCodes, D),
      }
    }
    const reconstructions = flat(decode(q, zRecon, labelRows(yInt.slice(0, m))))
    let sampleZ: Value = prior
    if (kind === 'vqvae') sampleZ = tensor(chunk(sumCodewords(book, priorCodes, 1), L))
    else if (kind === 'rqvae') sampleZ = tensor(chunk(sumCodewords(book, priorStageCodes, D), L))
    else if (kind === 'autoencoder') {
      // A plain autoencoder has no prior: draw from a Gaussian with the codes' mean and per-coordinate spread.
      const centre = mean(mu, 0)
      const spread = mean(square(sub(mu, centre)), 0)
      sampleZ = add(centre, mul(prior, sqrt(spread)))
    }
    return {
      step: t,
      codes,
      probeCodes,
      reconstructions,
      samples: samplesN > 0 ? flat(decode(q, sampleZ, labelRows(priorLabels))) : [],
      sampleLabels:
        kind === 'vqvae'
          ? priorCodes
          : kind === 'rqvae'
            ? Array.from({ length: samplesN }, (_, i) => priorStageCodes[i * D] ?? 0)
            : priorLabels,
      codebook: quantised ? book : null,
      used,
      ...rqPart,
    }
  }

  const every = Math.max(1, Math.round(steps / (options.checkpoints ?? 30)))
  const recordEvery = Math.max(1, Math.floor(steps / 200))
  const perEpoch = Math.ceil(n / B)
  let order: Int32Array = new Int32Array(0)
  const checkpoints: AutoencoderCheckpoint[] = []
  record(0, params)
  checkpoints.push(checkpoint(0, params))
  let diverged = false
  for (let t = 0; t < steps; t++) {
    const j = t % perEpoch
    if (j === 0) order = Int32Array.from(toFlat(permutation(foldIn(foldIn(root, 8), t / perEpoch), n)))
    const idx = Array.from(order.subarray(j * B, Math.min(n, (j + 1) * B)))
    const xb = take(X, idx)
    const lb = labels ? take(labels, idx) : null
    const stepKey = foldIn(foldIn(root, 9), t)
    const weight = klWeight(t)
    // The EMA update reads the batch's encoder outputs and codes before the step (the codebook gets no gradient).
    const emaBatch = emaState ? stopGradient(encode(params, xb, lb)) : null
    const emaCodes = emaBatch ? vectorQuantise(emaBatch, params.codebook).indices : null
    const { value, grad } = valueAndGrad((q: P) => lossParts(q, xb, lb, stepKey, weight).loss)(params)
    const { updates, state } = optimiser.update(grad, optState, params)
    params = applyUpdates(params, updates) as P
    optState = state
    if (emaState && emaBatch && emaCodes) {
      emaState = vqEmaUpdate(emaState, emaBatch, emaCodes, { decay: emaDecay })
      params = { ...params, codebook: emaState.codebook }
    }
    const k = t + 1
    if (!Number.isFinite(scalar(value))) {
      diverged = true
      break
    }
    if (k % recordEvery === 0 || k === steps) record(k, params)
    if (k % every === 0 || k === steps) checkpoints.push(checkpoint(k, params))
    if (k % 10 === 0) progress(k / steps)
  }
  progress(1)
  return { kind, steps, data: data.x.flat(), labels: yInt, history, checkpoints, diverged }
}

const chunk = (v: readonly number[], width: number): number[][] =>
  Array.from({ length: Math.floor(v.length / width) }, (_, i) => v.slice(i * width, (i + 1) * width))
