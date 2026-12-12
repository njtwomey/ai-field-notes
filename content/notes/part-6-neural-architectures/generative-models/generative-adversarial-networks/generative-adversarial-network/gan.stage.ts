/**
 * The GAN explorer's training run, in the site's stage worker: a generator and a discriminator (two hidden layers of
 * 24 units each; ReLU in the generator, leaky ReLU in the discriminator) trained by the engine's `ganAlgorithm` on a
 * labelled 2-D dataset of 400 points, with a checkpoint every tenth of the run: generated samples from fixed noise, the
 * discriminator's field on a grid and the mode coverage of the samples under the data's exact density.
 */
import { generate } from 'omai-engine/data'
import { gaussianRing, moons, pinwheel, spirals } from 'omai-engine/datasets'
import type { GanObjective } from 'omai-engine/losses'
import { ganAlgorithm, LeakyReLU, mlp, type Params, ReLU } from 'omai-engine/nn'
import { adam } from 'omai-engine/optim'
import { foldIn, keyFromPath, normal, randint } from 'omai-engine/random'
import { quantile } from 'omai-engine/stats'
import { argmax, sigmoid, take, tensor, type Tensor, toArray, toFlat, type Value } from 'omai-engine/tensor'
import { runAlgorithm } from 'omai-engine/trace'

/** The target distributions. */
export type GanDataset = 'ring' | 'pinwheel' | 'moons' | 'spirals'
/** The games: the objectives the discriminator and the generator optimise. */
export type GanGame = Extract<GanObjective, 'non-saturating' | 'minimax' | 'wasserstein' | 'hinge'>

/** What one run needs. */
export interface GanInput {
  readonly dataset: GanDataset
  readonly game: GanGame
  readonly criticSteps: number
  readonly steps: number
  readonly seed: number
}

/** One checkpoint, plain arrays only. */
export interface GanCheckpoint {
  readonly step: number
  /** Generated points from the fixed noise. */
  readonly samples: number[][]
  /** The discriminator on the grid, row i at gridX[i] on the second axis: D(x) for the probability games, else the score. */
  readonly field: number[][]
  /** Modes holding enough high-quality generated points, out of all modes. */
  readonly coverage: { readonly hit: number; readonly modes: number }
}

/** A run: the data, the grid, the losses after each generator step and the checkpoints. */
export interface GanResult {
  readonly data: number[][]
  readonly box: number
  readonly gridX: number[]
  readonly generatorLoss: number[]
  readonly criticLoss: number[]
  readonly checkpoints: GanCheckpoint[]
}

const N = 400
const HIDDEN = 24
const LATENT = 2
const BATCH = 128
const SAMPLES = 250
const GRID = 32
const CHECKPOINTS = 10

/** The labelled dataset with its exact density. */
function dataset(name: GanDataset) {
  const key = keyFromPath(0, 'gan', name)
  if (name === 'ring') return generate(gaussianRing, { knobs: { n: N }, key })
  if (name === 'pinwheel') return generate(pinwheel, { knobs: { n: N }, key })
  if (name === 'moons') return generate(moons, { knobs: { n: N, noise: 0.08 }, key })
  return generate(spirals, { knobs: { n: N, arms: 2, noise: 0.04 }, key })
}

/**
 * Mode coverage (after Srivastava et al. 2017 and Metz et al. 2017): a generated point is high quality when its log
 * density under the data is at least the 1% quantile of the real points' log densities, and belongs to its most
 * probable mode; a mode j is hit when it holds at least 0.2 π_j n high-quality points of the n generated.
 */
function coverage(
  logProb: (x: Value) => Value,
  posterior: (x: Value) => Value,
  threshold: number,
  priors: readonly number[],
  samples: Tensor,
) {
  const lp = toFlat(logProb(samples))
  const mode = toFlat(argmax(posterior(samples), 1))
  const counts = priors.map(() => 0)
  lp.forEach((v, i) => {
    if (v >= threshold) counts[mode[i]]++
  })
  const n = lp.length
  return { hit: counts.filter((c, j) => c >= 0.2 * priors[j] * n).length, modes: priors.length }
}

/** Trains the GAN and returns the data, the grid, the losses and a checkpoint every tenth of the run. */
export function trainGan(input: GanInput, progress: (fraction: number) => void): GanResult {
  const d = dataset(input.dataset)
  const x = d.data.x as Tensor
  const y = toFlat(d.data.y)
  const points = toArray(x) as number[][]
  const logProb = d.truth.logProb
  const posterior = d.truth.posterior
  if (!logProb || !posterior) throw new Error(`gan: ${input.dataset} has no exact density`)
  const K = d.data.classes.length
  const priors = Array.from({ length: K }, (_, j) => y.filter((v) => v === j).length / y.length)
  const threshold = quantile(logProb(x), 0.01)

  // The plotting box: 1.3 times the data's extent, rounded up to a half; the grid holds the cell centres.
  const extent = Math.max(...points.flat().map(Math.abs))
  const box = Math.ceil(extent * 1.3 * 2) / 2
  const gridX = Array.from({ length: GRID }, (_, i) => -box + ((i + 0.5) * 2 * box) / GRID)
  const grid = tensor(gridX.flatMap((gy) => gridX.map((gx) => [gx, gy])))

  const key = (...path: (string | number)[]) => keyFromPath(0, 'gan', input.seed, ...path)
  const generator = mlp([LATENT, HIDDEN, HIDDEN, 2], { activation: () => new ReLU(), key: key('generator') })
  const discriminator = mlp([2, HIDDEN, HIDDEN, 1], { activation: () => new LeakyReLU(), key: key('critic') })
  const probability = input.game === 'non-saturating' || input.game === 'minimax'
  const alg = ganAlgorithm({
    generator,
    discriminator,
    generatorOptimizer: adam({ learningRate: 0.001 }),
    discriminatorOptimizer: adam({ learningRate: 0.002 }),
    noiseDim: LATENT,
    // Real batches drawn with replacement from the 400 points.
    sampleReal: (n, k) => take(x, randint(k, [n], 0, N), 0),
    batchSize: BATCH,
    rounds: input.steps,
    objective: input.game,
    nCritic: input.criticSteps,
    gradientPenalty: input.game === 'wasserstein' ? 10 : 0,
    // No tracks: the checkpoints below are all the figure shows.
    trackEvery: Number.MAX_SAFE_INTEGER,
  })
  const shownZ = normal(key('shown'), [SAMPLES, LATENT])
  const checkpoint = (params: Readonly<Record<string, Params>>, step: number): GanCheckpoint => {
    const samples = generator.apply(params['generator'] as Params, shownZ) as Tensor
    const raw = discriminator.apply(params['discriminator'] as Params, grid)
    const field = toFlat(probability ? sigmoid(raw) : raw)
    return {
      step,
      samples: toArray(samples) as number[][],
      field: gridX.map((_, i) => Array.from(field.slice(i * GRID, (i + 1) * GRID))),
      coverage: coverage(logProb, posterior, threshold, priors, samples),
    }
  }
  const every = Math.max(1, Math.round(input.steps / CHECKPOINTS))
  const out: GanCheckpoint[] = []
  const generatorLoss: number[] = []
  const criticLoss: number[] = []
  runAlgorithm(
    {
      ...alg,
      init: (k) => {
        const s = alg.init(k)
        out.push(checkpoint(s.params, 0))
        return s
      },
      step: (s, ctx) => {
        const next = alg.step(s, ctx)
        generatorLoss.push(next.losses['generator'] ?? Number.NaN)
        criticLoss.push(next.losses['discriminator'] ?? Number.NaN)
        if (next.round % every === 0 || next.round === input.steps) {
          out.push(checkpoint(next.params, next.round))
          progress(next.round / input.steps)
        }
        return next
      },
    },
    { maxSteps: input.steps, key: foldIn(key('run'), 0) },
  )
  return { data: points, box, gridX, generatorLoss, criticLoss, checkpoints: out }
}
