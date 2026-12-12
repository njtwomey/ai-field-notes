/**
 * A binary restricted Boltzmann machine on the bars-and-stripes patterns, composed from the engine's RBM block
 * (`omai-engine/nn/blocks`): training by CD-k or persistent contrastive divergence (`contrastiveDivergenceAlgorithm`,
 * stepped with `iterate`), the exact mean log-likelihood by summing over the 2^H hidden states (`rbmLogLikelihood`),
 * and block Gibbs sampling (`rbmGibbs`) for the chains and reconstructions. The patterns are the engine's
 * `barsAndStripes` dataset.
 */
import { generate } from 'omai-engine/data'
import { barsAndStripes as barsAndStripesData } from 'omai-engine/datasets'
import type { Params } from 'omai-engine/nn'
import {
  contrastiveDivergenceAlgorithm,
  rbmGibbs,
  rbmLogLikelihood,
  rbmParamsOf,
  sampleBinary,
} from 'omai-engine/nn/blocks'
import { foldIn, type Key } from 'omai-engine/random'
import { fromStorage, full, item, mul, reshape, toArray, toFlat, type Value } from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'

/** W is V × H, row-major: W[i·H + j] joins visible i and hidden j (the layout of the engine's `weight`). */
export type Rbm = { V: number; H: number; W: Float64Array; b: Float64Array; c: Float64Array }

export type Method = 'cd1' | 'cd10' | 'pcd'
export type RbmSnapshot = { epoch: number; W: Float64Array; b: Float64Array; c: Float64Array; logLik: number }

/** Standard deviation of the initial weights. */
const INIT_STD = 0.05

/** Every distinct bars-and-stripes pattern on a side × side grid (2^{side+1} − 2 rows of side² pixels). */
export function barsAndStripes(side: number): number[][] {
  const { images } = generate(barsAndStripesData, { knobs: { side, all: true } }).data
  return toArray(reshape(images, [-1, side * side])) as number[][]
}

/** The machine as the engine's parameters, optionally divided by a temperature T (every conditional becomes σ(a/T)). */
export function paramsOf(m: Rbm, T = 1): Params {
  const scale = (v: Float64Array, shape: number[]) => mul(fromStorage(v, shape, 'float64'), 1 / T)
  return { weight: scale(m.W, [m.V, m.H]), vbias: scale(m.b, [m.V]), hbias: scale(m.c, [m.H]) }
}

const flat = (v: Value): Float64Array => Float64Array.from(toFlat(v), Number)

/**
 * Train with mini-batches of `batch` rows, one engine step per mini-batch and `ceil(N / batch)` steps per epoch. CD-k
 * restarts each negative chain at the data and runs k block-Gibbs rounds; PCD keeps its chains across updates and runs
 * one round per update. The same seed gives every method the same initial weights. The exact log-likelihood is
 * evaluated every `every` epochs.
 */
export function trainRbm(
  data: number[][],
  H: number,
  {
    epochs,
    rate,
    method,
    batch,
    seed,
    every = 5,
  }: {
    epochs: number
    rate: number
    method: Method
    batch: number
    /** Integer seed of the run: the initial weights and every mini-batch and Gibbs draw. */
    seed: number
    /** Epochs between exact log-likelihood evaluations. */
    every?: number
  },
): RbmSnapshot[] {
  const perEpoch = Math.ceil(data.length / batch)
  const algorithm = contrastiveDivergenceAlgorithm(data, {
    hidden: H,
    mode: method === 'pcd' ? 'pcd' : 'cd',
    k: method === 'cd10' ? 10 : 1,
    learningRate: rate,
    batchSize: batch,
    std: INIT_STD,
  })
  const snaps: RbmSnapshot[] = []
  let logLik = Number.NaN
  for (const { t, state } of iterate(algorithm, { seed, maxSteps: epochs * perEpoch })) {
    if (t % perEpoch !== 0) continue
    const epoch = t / perEpoch
    if (epoch % every === 0 || epoch === epochs) logLik = item(rbmLogLikelihood(rbmParamsOf(state), data))
    snaps.push({ epoch, W: flat(state.weight), b: flat(state.vbias), c: flat(state.hbias), logLik })
  }
  return snaps
}

/** `chains` block-Gibbs chains from uniformly random pixels, after `steps` rounds at temperature T. */
export function gibbsChains(m: Rbm, chains: number, steps: number, T: number, key: Key): Float64Array[] {
  const start = sampleBinary(foldIn(key, 0), full([chains, m.V], 0.5))
  const end = steps > 0 ? rbmGibbs(paramsOf(m, T), start, steps, foldIn(key, 1)).visible : start
  return (toArray(end) as number[][]).map((row) => Float64Array.from(row))
}

/** One-step reconstructions p(v | h) with h drawn from p(h | v), one per row of `data`. */
export function reconstruct(m: Rbm, data: number[][], key: Key): Float64Array[] {
  return (toArray(rbmGibbs(paramsOf(m), data, 1, key).visibleMean) as number[][]).map((row) => Float64Array.from(row))
}
