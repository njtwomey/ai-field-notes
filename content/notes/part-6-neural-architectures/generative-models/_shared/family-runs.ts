/**
 * The six training runs of the comparison of deep generative model families, composed from omai-engine calls. One
 * 2-D training set (eight Gaussians on a ring, or two moons) is fitted by six models of about the same size (two hidden
 * layers), each with its own objective:
 *
 * - `vae`: a variational autoencoder (2-D latent, Gaussian decoder with a learned noise scale per coordinate) trained on
 *   the negative ELBO; its held-out score is the negative ELBO, an upper bound on the negative log-likelihood.
 * - `flow`: a RealNVP flow of six affine couplings (`blocks.AffineCoupling`) trained by maximum likelihood; exact.
 * - `gan`: a non-saturating GAN (`ganAlgorithm`); no likelihood.
 * - `ebm`: an energy network trained by contrastive (persistent) Langevin sampling with the engine's `ulaKernel`; its
 *   log-likelihood is normalised by summing exp(-E) over a grid, which is possible only because the data are 2-D.
 * - `diffusion`: a DDPM with 50 steps of a linear schedule, trained by the engine's `diffusionTrainer` on noise
 *   prediction and sampled by its DDPM sampler; its held-out score is the variational bound of Ho et al. (2020),
 *   estimated with one noise draw per point and step.
 * - `flow-matching`: a velocity network trained by conditional flow matching on straight paths; its log-likelihood is
 *   exact up to ODE error, computed by the engine's `CNF` block (instantaneous change of variables, exact trace).
 *
 * Every run reports its samples, its held-out negative log-likelihood (or bound), the network passes per sample, the
 * training time and two sample scores from the data's exact density: the share of samples in the data's high-density
 * region (precision) and the number of modes holding their share of those samples (coverage).
 */
import { valueAndGrad } from 'omai-engine/autodiff'
import { generate } from 'omai-engine/data'
import { gaussianRing, moons } from 'omai-engine/datasets'
import { euler, odeint, odeSolver } from 'omai-engine/dynamics/ode'
import { blocks, ganAlgorithm, LeakyReLU, mlp, type Params, ReLU, SiLU } from 'omai-engine/nn'
import { adam, applyUpdates, chain, clipByGlobalNorm, cosineDecay } from 'omai-engine/optim'
import { foldIn, type Key, keyFromPath, normal, randint, uniform } from 'omai-engine/random'
import { target, ulaKernel } from 'omai-engine/sampling'
import {
  diffusionTrainer,
  discreteSchedule,
  linearBetas,
  networkModel,
  sampleDiffusion,
  scoreNetwork,
} from 'omai-engine/stochastic'
import { quantile } from 'omai-engine/stats'
import {
  add,
  argmax,
  concat,
  div,
  exp,
  full,
  item,
  mean,
  mul,
  neg,
  reshape,
  slice,
  square,
  sub,
  sum,
  take,
  tensor,
  type Tensor,
  toArray,
  toFlat,
  type Value,
} from 'omai-engine/tensor'
import { runAlgorithm } from 'omai-engine/trace'

/** The model families, in the order the figure shows them. */
export type Family = 'vae' | 'flow' | 'gan' | 'ebm' | 'diffusion' | 'flow-matching'
export const FAMILIES: readonly Family[] = ['vae', 'flow', 'gan', 'ebm', 'diffusion', 'flow-matching']

/** The training sets. */
export type FamilyDataset = 'ring' | 'moons'

/** What one run needs besides the family. */
export interface FamilyInput {
  readonly dataset: FamilyDataset
  /** Optimiser updates per model (minibatches of 128). */
  readonly steps: number
  readonly seed: number
}

/** How a family scores held-out data. */
export type LikelihoodKind = 'exact' | 'bound' | 'grid' | 'none'

/** One trained model, plain arrays only. */
export interface FamilyRun {
  readonly family: Family
  /** Generated points. */
  readonly samples: number[][]
  readonly likelihood: LikelihoodKind
  /** Held-out negative log-likelihood in nats per point (an upper bound for `bound`), null for `none`. */
  readonly nll: number | null
  /** Network evaluations per generated sample. */
  readonly passes: number
  /** Training time in milliseconds. */
  readonly trainMs: number
  /** The training objective about 40 times over the run. */
  readonly loss: { readonly step: number[]; readonly value: number[] }
  /** Share of samples whose true log density is at least the 1% quantile of the held-out data's. */
  readonly precision: number
  /** Modes holding at least a fifth of their share of high-density samples, out of all modes. */
  readonly modes: { readonly hit: number; readonly total: number }
}

const N = 512
const BATCH = 128
const HIDDEN = 32
const SAMPLES = 400
const RATE = 1e-2
const LOG_2PI = Math.log(2 * Math.PI)
const RECORDS = 40

/** The training or held-out set, with its exact log density and mode posterior. */
function dataset(name: FamilyDataset, part: number) {
  const key = keyFromPath(0, 31, name === 'ring' ? 1 : 2, part)
  const d =
    name === 'ring'
      ? generate(gaussianRing, { knobs: { n: N, modes: 8, radius: 2, sd: 0.15 }, key })
      : generate(moons, { knobs: { n: N, noise: 0.08 }, key })
  const logProb = d.truth.logProb
  const posterior = d.truth.posterior
  if (!logProb || !posterior) throw new Error(`family-runs: ${name} has no exact density`)
  return { x: d.data.x as Tensor, y: Array.from(toFlat(d.data.y)), classes: d.data.classes.length, logProb, posterior }
}

type Objective<P> = (params: P, step: number) => Value

/** Adam with gradient clipping and a cosine-decayed rate on any objective; records the objective about `RECORDS` times. */
function adamLoop<P>(
  start: P,
  objective: Objective<P>,
  steps: number,
  progress: (fraction: number) => void,
  rate = RATE,
  clip = 10,
) {
  const optimiser = chain(clipByGlobalNorm(clip), adam({ learningRate: cosineDecay(rate, steps, 0.05) }))
  let params = start
  let state = optimiser.init(params)
  const loss = { step: [] as number[], value: [] as number[] }
  const every = Math.max(1, Math.floor(steps / RECORDS))
  let total = 0
  for (let s = 0; s < steps; s++) {
    const { value, grad } = valueAndGrad((p: P) => objective(p, s))(params)
    const { updates, state: next } = optimiser.update(grad, state, params)
    params = applyUpdates(params, updates) as P
    state = next
    total += item(value)
    if ((s + 1) % every === 0 || s + 1 === steps) {
      loss.step.push(s + 1)
      loss.value.push(total / ((s % every) + 1))
      total = 0
      progress((0.9 * (s + 1)) / steps)
    }
  }
  return { params, loss }
}

/** Rows of a matrix `[n, 2]` as point lists. */
const rows = (v: Value) => toArray(v) as number[][]

/** Columns [a, b) of a matrix. */
const cols = (v: Value, a: number, b: number) => slice(v, [0, a], [v.shape[0] ?? 1, b])

/** log N(x; 0, I) per row of a `[n, 2]` matrix. */
const stdNormalLogProb = (z: Value): Value => sub(mul(sum(square(z), -1), -0.5), LOG_2PI)

interface Context {
  readonly train: Tensor
  readonly test: Tensor
  readonly box: number
  readonly steps: number
  readonly key: (...path: number[]) => Key
  readonly batch: (step: number) => Value
  readonly progress: (fraction: number) => void
}

interface Trained {
  readonly samples: Value
  readonly likelihood: LikelihoodKind
  readonly nll: number | null
  readonly passes: number
  readonly loss: { readonly step: number[]; readonly value: number[] }
}

/** A variational autoencoder with a 2-D latent and a learned decoder noise scale. */
function trainVae(c: Context): Trained {
  const L = 2
  const encoder = mlp([2, HIDDEN, HIDDEN, 2 * L], { activation: () => new SiLU(), key: c.key(1, 0) })
  const decoder = mlp([L, HIDDEN, HIDDEN, 2], { activation: () => new SiLU(), key: c.key(1, 1) })
  type P = { encoder: Params; decoder: Params; logSigma: Value }
  /** The negative ELBO per row, with one reparameterised draw of z. */
  const negElbo = (p: P, x: Value, k: Key): Value => {
    const n = x.shape[0] ?? 1
    const h = encoder.apply(p.encoder, x)
    const mu = cols(h, 0, L)
    const logVar = cols(h, L, 2 * L)
    const z = add(mu, mul(exp(mul(logVar, 0.5)), normal(k, [n, L])))
    const out = decoder.apply(p.decoder, z)
    const sigma = exp(p.logSigma)
    const nll = add(sum(add(div(square(sub(x, out)), mul(square(sigma), 2)), p.logSigma), -1), LOG_2PI)
    const kl = mul(sum(sub(add(square(mu), exp(logVar)), add(logVar, 1)), -1), 0.5)
    return add(nll, kl)
  }
  const start: P = {
    encoder: encoder.params,
    decoder: decoder.params,
    logSigma: tensor([Math.log(0.3), Math.log(0.3)]),
  }
  const { params, loss } = adamLoop<P>(
    start,
    (p, s) => mean(negElbo(p, c.batch(s), c.key(1, 2, s))),
    c.steps,
    c.progress,
  )
  // Held-out bound: the negative ELBO averaged over 8 draws of z per point.
  let bound = 0
  for (let r = 0; r < 8; r++) bound += item(mean(negElbo(params, c.test, c.key(1, 3, r)))) / 8
  const z = normal(c.key(1, 4), [SAMPLES, L])
  const samples = add(decoder.apply(params.decoder, z), mul(exp(params.logSigma), normal(c.key(1, 5), [SAMPLES, 2])))
  return { samples, likelihood: 'bound', nll: bound, passes: 1, loss }
}

/** A RealNVP flow of six affine couplings, trained by maximum likelihood. */
function trainFlow(c: Context): Trained {
  const K = 6
  const couplings = Array.from(
    { length: K },
    (_, k) =>
      new blocks.AffineCoupling(mlp([2, HIDDEN, HIDDEN, 4], { activation: () => new SiLU(), key: c.key(2, k) }), 2, {
        parity: k % 2,
      }),
  )
  const logDensity = (ps: Params[], x: Value): Value => {
    let h = x
    let logDet: Value = tensor(0)
    couplings.forEach((layer, k) => {
      const r = layer.apply(ps[k] as Params, h)
      h = r.output
      logDet = add(logDet, r.logDet)
    })
    return add(stdNormalLogProb(h), logDet)
  }
  const { params, loss } = adamLoop<Params[]>(
    couplings.map((layer) => layer.params),
    (ps, s) => neg(mean(logDensity(ps, c.batch(s)))),
    c.steps,
    c.progress,
    RATE,
    50,
  )
  let h: Value = normal(c.key(2, 99), [SAMPLES, 2])
  for (let k = K - 1; k >= 0; k--) h = (couplings[k] as blocks.AffineCoupling).inverse(params[k] as Params, h).output
  return { samples: h, likelihood: 'exact', nll: -item(mean(logDensity(params, c.test))), passes: 1, loss }
}

/** A non-saturating GAN: generator and discriminator of two hidden layers, one critic step per generator step. */
function trainGan(c: Context): Trained {
  const generator = mlp([2, HIDDEN, HIDDEN, 2], { activation: () => new ReLU(), key: c.key(3, 0) })
  const discriminator = mlp([2, HIDDEN, HIDDEN, 1], { activation: () => new LeakyReLU(), key: c.key(3, 1) })
  const alg = ganAlgorithm({
    generator,
    discriminator,
    generatorOptimizer: adam({ learningRate: 0.002, b1: 0.5 }),
    discriminatorOptimizer: adam({ learningRate: 0.002, b1: 0.5 }),
    noiseDim: 2,
    sampleReal: (n, k) => take(c.train, randint(k, [n], 0, N), 0),
    batchSize: BATCH,
    rounds: c.steps,
    objective: 'non-saturating',
    nCritic: 1,
    trackEvery: Number.MAX_SAFE_INTEGER,
  })
  const loss = { step: [] as number[], value: [] as number[] }
  const every = Math.max(1, Math.floor(c.steps / RECORDS))
  let generatorParams: Params = generator.params
  runAlgorithm(
    {
      ...alg,
      step: (s, ctx) => {
        const next = alg.step(s, ctx)
        if (next.round % every === 0 || next.round === c.steps) {
          loss.step.push(next.round)
          loss.value.push(next.losses['generator'] ?? Number.NaN)
          c.progress((0.9 * next.round) / c.steps)
        }
        generatorParams = next.params['generator'] as Params
        return next
      },
    },
    { maxSteps: c.steps, key: c.key(3, 2) },
  )
  const samples = generator.apply(generatorParams, normal(c.key(3, 3), [SAMPLES, 2])) as Value
  return { samples, likelihood: 'none', nll: null, passes: 1, loss }
}

/** Langevin steps per training update, and per sample when generating. */
const EBM_TRAIN_CHAIN = 5
const EBM_SAMPLE_CHAIN = 100
const EBM_STEP = 0.01
const EBM_GRID = 80

/**
 * An energy network trained by persistent contrastive divergence: each update moves a buffer of 128 chains by
 * `EBM_TRAIN_CHAIN` unadjusted Langevin steps (5% of the chains restart from uniform noise in the box), then lowers
 * the energy of a data batch and raises it at the chains, with a penalty 0.1 (E⁺² + E⁻²) that keeps energies small.
 */
function trainEbm(c: Context): Trained {
  const energy = mlp([2, HIDDEN, HIDDEN, 1], { activation: () => new SiLU(), key: c.key(4, 0) })
  const E = (p: Params, x: Value): Value => reshape(energy.apply(p, x), [-1])
  /** Run `steps` ULA steps of the chains `[n, 2]` under the energy with parameters `p`. */
  const langevin = (p: Params, start: Value, steps: number, k: Key): Value => {
    const n = start.shape[0] ?? 1
    const kernel = ulaKernel(
      target((v) => neg(sum(E(p, reshape(v, [n, 2])))), 2 * n),
      { stepSize: EBM_STEP },
    )
    let state = kernel.init(toFlat(start))
    for (let t = 0; t < steps; t++) state = kernel.step(foldIn(k, t), state).state
    // Clamp diverged chains to the box so one bad chain shows as a bad sample, not as NaN.
    const out = Array.from(state.position, (v) => Math.max(-c.box, Math.min(c.box, v)))
    return reshape(tensor(out), [n, 2])
  }
  const noiseIn = (k: Key, n: number): Value => mul(sub(mul(uniform(k, [n, 2]), 2), 1), c.box)
  let buffer: Value = noiseIn(c.key(4, 1), BATCH)
  let params = energy.params
  const optimiser = chain(clipByGlobalNorm(10), adam({ learningRate: 1e-3, b1: 0 }))
  let state = optimiser.init(params)
  const loss = { step: [] as number[], value: [] as number[] }
  const every = Math.max(1, Math.floor(c.steps / RECORDS))
  for (let s = 0; s < c.steps; s++) {
    // Restart 5% of the chains from noise, then run the rest on from where they stopped.
    const restart = toFlat(uniform(c.key(4, 2, s), [BATCH]))
    const fresh = toArray(noiseIn(c.key(4, 3, s), BATCH)) as number[][]
    const old = toArray(buffer) as number[][]
    const startRows = old.map((row, i) => ((restart[i] ?? 1) < 0.05 ? (fresh[i] as number[]) : row))
    buffer = langevin(params, tensor(startRows), EBM_TRAIN_CHAIN, c.key(4, 4, s))
    const positives = c.batch(s)
    const negatives = buffer
    const { value, grad } = valueAndGrad((p: Params) => {
      const ePos = E(p, positives)
      const eNeg = E(p, negatives)
      return add(sub(mean(ePos), mean(eNeg)), mul(add(mean(square(ePos)), mean(square(eNeg))), 0.1))
    })(params)
    const { updates, state: next } = optimiser.update(grad, state, params)
    params = applyUpdates(params, updates) as Params
    state = next
    if ((s + 1) % every === 0 || s + 1 === c.steps) {
      loss.step.push(s + 1)
      loss.value.push(item(value))
      c.progress((0.9 * (s + 1)) / c.steps)
    }
  }
  // Normalise on a grid over the box: log Z ≈ log Σ exp(−E) + log(cell area).
  const cell = (2 * c.box) / EBM_GRID
  const centres = Array.from({ length: EBM_GRID }, (_, i) => -c.box + (i + 0.5) * cell)
  const grid = tensor(centres.flatMap((gy) => centres.map((gx) => [gx, gy])))
  const negE = toFlat(neg(E(params, grid)))
  const top = Math.max(...negE)
  const logZ = top + Math.log(negE.reduce((acc, v) => acc + Math.exp(v - top), 0)) + 2 * Math.log(cell)
  const nll = item(mean(E(params, c.test))) + logZ
  const samples = langevin(params, noiseIn(c.key(4, 5), SAMPLES), EBM_SAMPLE_CHAIN, c.key(4, 6))
  return { samples, likelihood: 'grid', nll, passes: EBM_SAMPLE_CHAIN, loss }
}

/**
 * Diffusion steps and the linear schedule of Ho et al. (2020) rescaled to T = 50 steps (β from 0.002 to 0.4, the
 * same as 10⁻⁴ to 0.02 over 1000 steps), as the engine's discrete schedule.
 */
const T = 50
const BETAS = linearBetas(T, { start: 0.002, end: 0.4 })

/**
 * A DDPM (Ho et al., 2020) with T = 50 steps: the engine's `scoreNetwork` (two hidden layers of 64, Fourier time
 * features) trained on noise prediction by `diffusionTrainer`, sampled by the engine's DDPM sampler, and scored by the
 * variational bound on −log p(x) (`diffusionBound`, standing in for a missing engine function).
 */
function trainDiffusion(c: Context): Trained {
  const schedule = discreteSchedule(BETAS)
  const network = scoreNetwork({ dim: 2, hidden: [2 * HIDDEN, 2 * HIDDEN], key: c.key(5, 0) })
  const optimiser = chain(clipByGlobalNorm(10), adam({ learningRate: cosineDecay(RATE, c.steps, 0.05) }))
  const trainer = diffusionTrainer({
    schedule,
    data: c.train,
    network,
    optimizer: optimiser,
    steps: c.steps,
    batchSize: BATCH,
  })
  const loss = { step: [] as number[], value: [] as number[] }
  const every = Math.max(1, Math.floor(c.steps / RECORDS))
  let step = 0
  const run = runAlgorithm(
    {
      ...trainer,
      step: (s, ctx) => {
        const next = trainer.step(s, ctx)
        step++
        if (step % every === 0 || step === c.steps) {
          loss.step.push(step)
          loss.value.push(next.loss)
          c.progress((0.9 * step) / c.steps)
        }
        return next
      },
    },
    { maxSteps: c.steps, key: c.key(5, 1) },
  )
  const model = networkModel(network, run.state.params)
  const samples = sampleDiffusion({ schedule, model, shape: [SAMPLES, 2], steps: T, method: 'ddpm' }, c.key(5, 2)).x
  // The network's step t sits at time t / T of the discrete schedule.
  const nll = diffusionBound((x, t) => model(x, t / T), BETAS, c.test, c.key(5, 3))
  return { samples, likelihood: 'bound', nll, passes: T, loss }
}

/**
 * The variational bound of a DDPM on −log p(x₀) in nats per point, for a noise-prediction network ε(x_t, t) at integer
 * steps t = 1, …, T and reverse variance σ_t² = β_t: L_T + Σ_{t ≥ 2} L_{t−1} + L_0 (Ho et al., 2020), with one noise
 * draw per point and step. Stands in for a missing engine function (`diffusionElbo` in OMAI_ENGINE_GAPS.md).
 */
export function diffusionBound(
  epsilon: (xt: Value, t: number) => Value,
  betas: readonly number[],
  x0: Value,
  k: Key,
): number {
  const steps = betas.length
  const alphaBar: number[] = [1]
  betas.forEach((b, i) => alphaBar.push((alphaBar[i] as number) * (1 - b)))
  const n = x0.shape[0] ?? 1
  const d = x0.shape[1] ?? 1
  const last = alphaBar[steps] as number
  // L_T = KL(q(x_T | x_0) ‖ N(0, I)), per coordinate ½ (ᾱ_T x² − ᾱ_T − log(1 − ᾱ_T)).
  let bound = item(mean(sum(sub(mul(square(x0), last * 0.5), 0.5 * (last + Math.log(1 - last))), -1)))
  for (let t = 1; t <= steps; t++) {
    const b = betas[t - 1] as number
    const a = 1 - b
    const ab = alphaBar[t] as number
    const eps = normal(foldIn(k, t), [n, d])
    const xt = add(mul(x0, Math.sqrt(ab)), mul(eps, Math.sqrt(1 - ab)))
    const e = epsilon(xt, t)
    if (t >= 2) {
      // KL(N(μ̃, β̃_t I) ‖ N(μ_θ, β_t I)): the variance mismatch per coordinate plus ‖μ̃ − μ_θ‖² / (2 β_t), where
      // μ̃ − μ_θ = β_t (ε_θ − ε) / √(α_t (1 − ᾱ_t)).
      const ratio = (1 - (alphaBar[t - 1] as number)) / (1 - ab)
      const error = item(mean(sum(square(sub(e, eps)), -1)))
      bound += 0.5 * d * (ratio - 1 - Math.log(ratio)) + (error * b) / (2 * a * (1 - ab))
    } else {
      // L_0 = −log N(x_0; μ_θ(x_1, 1), β_1 I).
      const mu = div(sub(xt, mul(e, b / Math.sqrt(1 - ab))), Math.sqrt(a))
      bound += item(mean(sum(square(sub(x0, mu)), -1))) / (2 * b) + 0.5 * d * Math.log(2 * Math.PI * b)
    }
  }
  return bound
}

/** Euler steps when sampling a flow-matching model, and the RK4 step of its likelihood. */
const FM_STEPS = 20
const FM_LIKELIHOOD_DT = 1 / 20

/**
 * Conditional flow matching on straight paths (Lipman et al., 2023): x_t = (1 − t) x₀ + t x₁ with x₀ ~ N(0, I), and the
 * velocity network v_θ(x, t) regressed onto x₁ − x₀. Samples integrate dx/dt = v_θ from t = 0 to 1 with Euler steps;
 * the log-likelihood comes from the engine's `CNF` block, which carries data from t = 1 back to t = 0.
 */
function trainFlowMatching(c: Context): Trained {
  const net = mlp([3, 2 * HIDDEN, 2 * HIDDEN, 2], { activation: () => new SiLU(), key: c.key(6, 0) })
  const { params, loss } = adamLoop<Params>(
    net.params,
    (p, s) => {
      const x1 = c.batch(s)
      const x0 = normal(c.key(6, 1, s), [BATCH, 2])
      const t = uniform(c.key(6, 2, s), [BATCH, 1])
      const xt = add(mul(sub(1, t), x0), mul(t, x1))
      return mean(sum(square(sub(net.apply(p, concat([xt, t], 1)), sub(x1, x0))), -1))
    },
    c.steps,
    c.progress,
  )
  const v = (t: number, x: Value): Value => net.apply(params, concat([x, full([x.shape[0] ?? 1, 1], t)], 1))
  const times = Array.from({ length: FM_STEPS + 1 }, (_, i) => i / FM_STEPS)
  const path = odeint(v, normal(c.key(6, 3), [SAMPLES, 2]), times, { method: euler({ dt: 1 / FM_STEPS }) })
  const samples = reshape(take(path, tensor([FM_STEPS]), 0), [SAMPLES, 2])
  const cnf = new blocks.CNF(2, {
    solver: odeSolver('RK4', { dt: FM_LIKELIHOOD_DT }),
    field: net,
    timeDependent: true,
    interval: [1, 0],
  })
  const nll = -item(mean(cnf.logProb({ field: params }, c.test)))
  return { samples, likelihood: 'exact', nll, passes: FM_STEPS, loss }
}

const TRAINERS: Record<Family, (c: Context) => Trained> = {
  vae: trainVae,
  flow: trainFlow,
  gan: trainGan,
  ebm: trainEbm,
  diffusion: trainDiffusion,
  'flow-matching': trainFlowMatching,
}

/** One family's run with the data it was trained on. */
export interface FamilyResult {
  readonly data: number[][]
  /** Half-width of the square plotting box. */
  readonly box: number
  /** Negative log-likelihood of the held-out points under the true density: the best any model can score. */
  readonly referenceNll: number
  readonly run: FamilyRun
}

/**
 * Train one family on one dataset and score it.
 *
 * @param input - The family, the dataset, the updates and the seed.
 * @param progress - Called with the fraction done (0 at the start, 1 at the end).
 * @returns The data, the reference score and the run.
 */
export function trainFamily(
  input: FamilyInput & { readonly family: Family },
  progress: (fraction: number) => void = () => {},
): FamilyResult {
  const train = dataset(input.dataset, 0)
  const test = dataset(input.dataset, 1)
  const points = rows(train.x)
  const extent = Math.max(...points.flat().map(Math.abs))
  const box = Math.ceil(extent * 1.3 * 2) / 2
  const steps = Math.max(1, Math.round(input.steps))
  const key = (...path: number[]) => keyFromPath(input.seed, 32, ...path)
  const context: Context = {
    train: train.x,
    test: test.x,
    box,
    steps,
    key,
    batch: (s) => take(train.x, randint(key(0, s), [BATCH], 0, N), 0),
    progress,
  }
  progress(0)
  const started = performance.now()
  const trained = TRAINERS[input.family](context)
  const trainMs = performance.now() - started
  // The data's high-density region: log p at least the 1% quantile over held-out points.
  const threshold = quantile(test.logProb(test.x), 0.01)
  const priors = Array.from({ length: test.classes }, (_, j) => test.y.filter((v) => v === j).length / test.y.length)
  const lp = toFlat(test.logProb(trained.samples))
  const mode = toFlat(argmax(test.posterior(trained.samples), 1))
  const counts = priors.map(() => 0)
  let good = 0
  lp.forEach((v, j) => {
    if (v >= threshold) {
      good++
      const m = mode[j] ?? 0
      counts[m] = (counts[m] ?? 0) + 1
    }
  })
  const n = lp.length
  progress(1)
  return {
    data: points,
    box,
    referenceNll: -item(mean(test.logProb(test.x))),
    run: {
      family: input.family,
      samples: rows(trained.samples).map((p) => p.map((v) => (Number.isFinite(v) ? v : 0))),
      likelihood: trained.likelihood,
      nll: trained.nll,
      passes: trained.passes,
      trainMs,
      loss: trained.loss,
      precision: good / n,
      modes: { hit: counts.filter((c, j) => c >= 0.2 * (priors[j] ?? 0) * n).length, total: priors.length },
    },
  }
}
