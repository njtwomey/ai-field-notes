/**
 * The GAN showcase's training run, composed from omai-engine calls (a figure-specific run): an MLP generator (ReLU)
 * and discriminator (leaky ReLU) trained by `ganAlgorithm` with the chosen game and a per-player optimiser (Adam with
 * β₁ = 0.5, RMSProp or SGD), on 1000 points of a 2-d dataset. About 40 checkpoints, each with 512 generated points from
 * fixed latents, the discriminator on a 48 × 48 grid, the push −∇ₓ of the generator's loss at 64 of the points
 * (`valueAndGrad` of `generatorLoss`), and, where the data's density is known, the optimal discriminator
 * D* = p_data / (p_data + p_g) with p_g a Gaussian KDE (`gaussianKde`, its factor chosen by leave-one-out likelihood)
 * and the mode coverage. Plain arrays only, so the run crosses from the worker as it is.
 */
import { valueAndGrad } from 'omai-engine/autodiff'
import { generate } from 'omai-engine/data'
import { densitySamples, gaussianRing, moons, pinwheel, spirals, swissRoll } from 'omai-engine/datasets'
import { generatorLoss } from 'omai-engine/losses'
import { ganAlgorithm, LeakyReLU, mlp, ReLU, type Params } from 'omai-engine/nn'
import { adam, rmsprop, sgd, type GradientTransformation } from 'omai-engine/optim'
import { foldIn, keyFromPath, normal, randint } from 'omai-engine/random'
import { gaussianKde, quantile } from 'omai-engine/stats'
import { argmax, mul, sigmoid, take, tensor, toArray, toFlat, type Tensor, type Value } from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'

export type GanData = 'ring' | 'grid' | 'pinwheel' | 'roll' | 'moons' | 'spirals'
export type GanGame = 'minimax' | 'non-saturating' | 'wasserstein' | 'hinge'
export type GanOptimiser = 'adam' | 'rmsprop' | 'sgd'

/** What one run needs (plain data, so it crosses to the worker). */
export interface GanInput {
  readonly data: GanData
  readonly game: GanGame
  readonly criticSteps: number
  readonly hidden: number
  readonly generator: GanOptimiser
  readonly generatorRate: number
  readonly critic: GanOptimiser
  readonly criticRate: number
  readonly steps: number
  readonly batch: number
  readonly seed: number
}

/** One checkpoint. */
export interface GanCheckpoint {
  readonly step: number
  /** The generated points from the fixed latents, [x, y] pairs. */
  readonly samples: number[][]
  /** The discriminator on the grid, row i at gridX[i] on the second axis: D(x) for the probability games, else the score. */
  readonly field: number[][]
  /** −∇ₓ of the generator's loss at the first ARROWS generated points. */
  readonly push: number[][]
  /** D* on the grid (probability games with a known density; NaN where neither density has mass). */
  readonly optimal: number[][] | null
  /** Modes holding enough high-quality points, out of all modes, and the share of high-quality points. */
  readonly coverage: { readonly hit: number; readonly modes: number; readonly quality: number } | null
}

/** A run: the data and its mode centres, the grid, the losses after each generator step and the checkpoints. */
export interface GanRun {
  readonly input: GanInput
  readonly data: number[][]
  readonly modes: number[][]
  readonly box: number
  readonly gridX: number[]
  readonly generatorLoss: number[]
  readonly criticLoss: number[]
  readonly checkpoints: GanCheckpoint[]
}

const N = 1000
const LATENT = 2
const SAMPLES = 512
const ARROWS = 64
const GRID = 48
const CHECKPOINTS = 40
/** The log density at or below which, for both densities, D* is left undefined: neither puts mass there. */
const NEGLIGIBLE = -8

/** The dataset: points, mode labels, and the exact log density and mode posterior where known. */
function dataset(name: GanData, seed: number) {
  const key = keyFromPath(seed, 'lab-gan-data', name)
  const pick = () => {
    if (name === 'ring') return generate(gaussianRing, { knobs: { n: N }, key })
    if (name === 'grid') return generate(densitySamples, { knobs: { n: N, density: 'grid' }, key })
    if (name === 'pinwheel') return generate(pinwheel, { knobs: { n: N }, key })
    if (name === 'moons') return generate(moons, { knobs: { n: N, noise: 0.08 }, key })
    if (name === 'spirals') return generate(spirals, { knobs: { n: N, arms: 2, noise: 0.04 }, key })
    return null
  }
  const d = pick()
  if (d) {
    const x = d.data.x as Tensor
    return {
      x,
      labels: toFlat(d.data.y).map((v) => Math.round(v)),
      logProb: d.truth.logProb,
      posterior: d.truth.posterior,
    }
  }
  // The Swiss roll seen end on, scaled to the others' size; no labels and no known density.
  const roll = generate(swissRoll, { knobs: { n: N, dimension: 2, noise: 0.25 }, key })
  const pts = (toArray(roll.data.x) as number[][]).map(([a = 0, b = 0]) => [a / 5, b / 5])
  return { x: tensor(pts), labels: pts.map(() => 0), logProb: undefined, posterior: undefined }
}

/** The optimiser a player names: Adam with β₁ = 0.5, RMSProp or SGD at the rate. */
function optimiserOf(name: GanOptimiser, rate: number): GradientTransformation {
  if (name === 'adam') return adam({ learningRate: rate, b1: 0.5 })
  if (name === 'rmsprop') return rmsprop({ learningRate: rate })
  return sgd({ learningRate: rate })
}

/**
 * log p_g at the query points by a Gaussian KDE of the generated points, its bandwidth factor chosen by leave-one-out
 * log-likelihood on a grid of factors (Scott's rule oversmooths separated narrow modes). Null when the KDE cannot be
 * fitted (a collapsed generator whose points lie on a line or a point).
 */
function generatorLogDensity(samples: Tensor, at: Tensor): number[] | null {
  const n = samples.shape[0] ?? 0
  let best: { factor: number; score: number } | null = null
  try {
    for (const factor of [0.04, 0.06, 0.09, 0.13, 0.19, 0.28, 0.4]) {
      const kde = gaussianKde(samples, { bandwidth: factor })
      const c = toArray(kde.covariance) as number[][]
      const det = (c[0]?.[0] ?? 0) * (c[1]?.[1] ?? 0) - (c[0]?.[1] ?? 0) * (c[1]?.[0] ?? 0)
      if (!(det > 0)) return null
      // The kernel at zero distance, 1 / (2π √det C): removing it from each point's density leaves the others'.
      const self0 = 1 / (2 * Math.PI * Math.sqrt(det))
      const own = toFlat(kde.evaluate(samples))
      let score = 0
      for (const v of own) score += Math.log(Math.max(1e-300, (n * v - self0) / (n - 1)))
      if (!best || score > best.score) best = { factor, score }
    }
    if (!best) return null
    return toFlat(gaussianKde(samples, { bandwidth: best.factor }).logpdf(at))
  } catch {
    return null
  }
}

/** Train the GAN; yields the share done and returns the run. */
export function* ganRun(input: GanInput): Generator<number, GanRun> {
  const d = dataset(input.data, 0)
  const points = toArray(d.x) as number[][]
  const K = Math.max(...d.labels) + 1
  const modes = Array.from({ length: K }, (_, j) => {
    const own = points.filter((_, i) => d.labels[i] === j)
    return [0, 1].map((c) => own.reduce((a, p) => a + (p[c] ?? 0), 0) / Math.max(1, own.length))
  })
  const priors = Array.from({ length: K }, (_, j) => d.labels.filter((v) => v === j).length / N)
  const threshold = d.logProb ? quantile(d.logProb(d.x), 0.01) : Number.NaN

  // The plotting box: 1.3 times the data's extent, rounded up to a half; the grid holds the cell centres.
  const extent = Math.max(...points.flat().map(Math.abs))
  const box = Math.ceil(extent * 1.3 * 2) / 2
  const gridX = Array.from({ length: GRID }, (_, i) => -box + ((i + 0.5) * 2 * box) / GRID)
  const grid = tensor(gridX.flatMap((gy) => gridX.map((gx) => [gx, gy])))
  const dataLogGrid = d.logProb ? toFlat(d.logProb(grid)) : null
  const asRows = (v: ArrayLike<number>) =>
    gridX.map((_, i) => Array.from({ length: GRID }, (_, j) => v[i * GRID + j] ?? Number.NaN))

  const key = (...path: (string | number)[]) => keyFromPath(input.seed, 'lab-gan', ...path)
  const widths = [input.hidden, input.hidden]
  const generator = mlp([LATENT, ...widths, 2], { activation: () => new ReLU(), key: key('generator') })
  const discriminator = mlp([2, ...widths, 1], { activation: () => new LeakyReLU(), key: key('critic') })
  const probability = input.game === 'non-saturating' || input.game === 'minimax'
  const alg = ganAlgorithm({
    generator,
    discriminator,
    generatorOptimizer: optimiserOf(input.generator, input.generatorRate),
    discriminatorOptimizer: optimiserOf(input.critic, input.criticRate),
    noiseDim: LATENT,
    sampleReal: (n, k) => take(d.x, randint(k, [n], 0, N), 0),
    batchSize: input.batch,
    rounds: input.steps,
    objective: input.game,
    nCritic: input.criticSteps,
    gradientPenalty: input.game === 'wasserstein' ? 10 : 0,
    trackEvery: Number.MAX_SAFE_INTEGER,
  })
  const shownZ = normal(key('shown'), [SAMPLES, LATENT])

  const coverage = (samples: Tensor) => {
    if (!d.logProb) return null
    const lp = toFlat(d.logProb(samples))
    const rows = toArray(samples) as number[][]
    // The mode of each point: the most probable component, or the nearest mode centre when no posterior is known.
    const mode = d.posterior
      ? toFlat(argmax(d.posterior(samples), 1))
      : rows.map((p) => {
          let best = 0
          modes.forEach((m, j) => {
            const dj = Math.hypot((p[0] ?? 0) - (m[0] ?? 0), (p[1] ?? 0) - (m[1] ?? 0))
            const db = Math.hypot((p[0] ?? 0) - (modes[best]?.[0] ?? 0), (p[1] ?? 0) - (modes[best]?.[1] ?? 0))
            if (dj < db) best = j
          })
          return best
        })
    const counts = priors.map(() => 0)
    let good = 0
    lp.forEach((v, i) => {
      if (v >= threshold) {
        const j = mode[i] ?? 0
        counts[j] = (counts[j] ?? 0) + 1
        good++
      }
    })
    const n = lp.length
    return {
      hit: counts.filter((c, j) => c > 0 && c >= 0.2 * (priors[j] ?? 0) * n).length,
      modes: K,
      quality: good / n,
    }
  }

  const checkpoint = (params: Readonly<Record<string, Params>>, step: number): GanCheckpoint => {
    const gp = params['generator'] as Params
    const dp = params['discriminator'] as Params
    const samples = generator.apply(gp, shownZ) as Tensor
    const raw = discriminator.apply(dp, grid)
    const field = toFlat(probability ? sigmoid(raw) : raw)
    const first = take(samples, tensor(Array.from({ length: ARROWS }, (_, i) => i)), 0)
    const { grad } = valueAndGrad((x: Value) =>
      mul(generatorLoss(discriminator.apply(dp, x), { objective: input.game }), ARROWS),
    )(first)
    const push = (toArray(grad) as number[][]).map((r) => r.map((v) => -v))
    let optimal: number[][] | null = null
    if (dataLogGrid && probability) {
      const lg = generatorLogDensity(samples, grid)
      optimal = lg
        ? asRows(
            lg.map((g, i) => {
              const ld = dataLogGrid[i] ?? -Infinity
              if (!(Math.max(ld, g) > NEGLIGIBLE)) return Number.NaN
              const t = ld - g
              return t >= 0 ? 1 / (1 + Math.exp(-t)) : Math.exp(t) / (1 + Math.exp(t))
            }),
          )
        : null
    }
    return {
      step,
      samples: toArray(samples) as number[][],
      field: asRows(field),
      push,
      optimal,
      coverage: coverage(samples),
    }
  }

  const every = Math.max(1, Math.round(input.steps / CHECKPOINTS))
  const out: GanCheckpoint[] = []
  const generatorLosses: number[] = []
  const criticLosses: number[] = []
  for (const { state } of iterate(alg, { key: foldIn(key('run'), 0), maxSteps: input.steps })) {
    const round = state.round
    if (round === 0) {
      out.push(checkpoint(state.params, 0))
      continue
    }
    generatorLosses.push(state.losses['generator'] ?? Number.NaN)
    criticLosses.push(state.losses['discriminator'] ?? Number.NaN)
    const diverged = !Number.isFinite(state.losses['generator'] ?? 0)
    if (round % every === 0 || round === input.steps || diverged) {
      out.push(checkpoint(state.params, round))
      yield round / input.steps
    }
    if (diverged) break
  }
  return {
    input,
    data: points,
    modes,
    box,
    gridX,
    generatorLoss: generatorLosses,
    criticLoss: criticLosses,
    checkpoints: out,
  }
}
