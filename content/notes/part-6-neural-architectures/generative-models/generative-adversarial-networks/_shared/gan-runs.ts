/**
 * Training runs for the figures of the generative-adversarial-networks chapter, composed from omai-engine calls: the
 * stabilised GAN on the eight-Gaussian ring (R1 penalty, spectral normalisation, two time-scale learning rates), the
 * class-conditional GAN on a three-class ring (concatenation, projection and auxiliary-classifier discriminators), the
 * CycleGAN pair between two unpaired point clouds, and the WGAN critic with its Lipschitz constraint switched between a
 * gradient penalty, spectral normalisation and none. Each run returns plain arrays for the stage worker.
 *
 * The games are the engine's: `ganAlgorithm` (with `r1` and with `classes` and `conditioning`), `cycleGanAlgorithm` and
 * `criticAlgorithm`. This module chooses the networks, the data and what each checkpoint measures.
 */
import { generate } from 'omai-engine/data'
import { gaussianRing } from 'omai-engine/datasets'
import { grad } from 'omai-engine/autodiff'
import {
  type AlternatingState,
  criticAlgorithm,
  cycleGanAlgorithm,
  ganAlgorithm,
  LeakyReLU,
  Linear,
  type Module,
  mlp,
  modeCoverage,
  type Params,
  ReLU,
  Sequential,
  SpectralNorm,
} from 'omai-engine/nn'
import { adam, emd } from 'omai-engine/optim'
import { foldIn, type Key, keyFromPath, normal, randint, split, uniform } from 'omai-engine/random'
import {
  abs,
  add,
  concat,
  mean,
  mul,
  oneHot,
  sliceAxis,
  sub,
  sum,
  take,
  tensor,
  type Tensor,
  toArray,
  toFlat,
  type Value,
} from 'omai-engine/tensor'
import { type Algorithm, runAlgorithm } from 'omai-engine/trace'

const HIDDEN = 32
const LATENT = 2
const BATCH = 64
const SHOWN = 240
const CHECKPOINTS = 20

/** A discriminator from 2-D points (plus `extra` input columns) to `out` logits: leaky-ReLU MLP, optionally spectrally normalised. */
function discriminatorNet(inputs: number, out: number, spectral: boolean, key: Key): Module<Value, Value> {
  if (!spectral) return mlp([inputs, HIDDEN, HIDDEN, out], { activation: () => new LeakyReLU(0.2), key })
  const [k1, k2, k3] = split(key, 3) as Key[]
  const sn = (inp: number, o: number, k: Key) => new SpectralNorm(new Linear(inp, o, { key: k }), { key: foldIn(k, 1) })
  return new Sequential(
    sn(inputs, HIDDEN, k1),
    new LeakyReLU(0.2),
    sn(HIDDEN, HIDDEN, k2),
    new LeakyReLU(0.2),
    sn(HIDDEN, out, k3),
  ) as unknown as Module<Value, Value>
}

/** A generator MLP from `inputs` noise (and label) columns to 2-D points. */
function generatorNet(inputs: number, key: Key): Module<Value, Value> {
  return mlp([inputs, HIDDEN, HIDDEN, 2], { activation: () => new ReLU(), key })
}

/** Apply a player's module in evaluation mode with the buffers of the run (spectral normalisation's power-iteration vectors). */
function evaluate(module: Module<Value, Value>, state: AlternatingState, name: string, x: Value): Value {
  const buffers = state.buffers[name]
  return module.apply(state.params[name] as Params, x, buffers ? { train: false, buffers } : { train: false })
}

/** Rows of a tensor as number pairs. */
const rows = (v: Value): number[][] => toArray(v) as number[][]

/** Checkpoint rounds: 0, the last round and every `1 / count` of the run. */
function checkpointRounds(steps: number, count: number): Set<number> {
  const every = Math.max(1, Math.round(steps / count))
  const out = new Set<number>([0, steps])
  for (let r = every; r < steps; r += every) out.add(r)
  return out
}

/**
 * Run an alternating algorithm and take a checkpoint at round 0 and every `1 / count` of the run (twenty by default);
 * the loop stops after `steps` rounds.
 */
function runWithCheckpoints<S extends AlternatingState, K extends string, C>(
  alg: Algorithm<S, K>,
  steps: number,
  key: Key,
  checkpoint: (state: S) => C,
  progress: (fraction: number) => void,
  count = CHECKPOINTS,
): { checkpoints: C[]; losses: Record<string, number[]> } {
  const at = checkpointRounds(steps, count)
  const checkpoints: C[] = []
  const losses: Record<string, number[]> = {}
  const wrapped: Algorithm<S, K> = {
    ...alg,
    init: (k) => {
      const s = alg.init(k)
      checkpoints.push(checkpoint(s))
      return s
    },
    step: (s, ctx) => {
      const next = alg.step(s, ctx)
      for (const [name, v] of Object.entries(next.losses)) (losses[name] ??= []).push(v)
      if (at.has(next.round) && next.round > 0) {
        checkpoints.push(checkpoint(next))
        progress(next.round / steps)
      }
      return next
    },
  }
  runAlgorithm(wrapped, { maxSteps: steps, key })
  return { checkpoints, losses }
}

/** Rows of a data set drawn at random, for `sampleReal`. */
const draw = (x: Value) => (n: number, k: Key) => take(x, randint(k, [n], 0, x.shape[0] ?? 1), 0)

/** Gaussian modes on a ring of radius 2 with spread 0.1 (400 points), their labels and their centres. */
function ring(modes: number, seed: number) {
  const d = generate(gaussianRing, {
    knobs: { n: 400, modes, radius: 2, sd: 0.1 },
    key: keyFromPath(0, 'gan-ring', seed),
  })
  return {
    x: d.data.x as Tensor,
    y: toFlat(d.data.y),
    centres: d.truth.latents?.['centers'] as number[][],
  }
}

// ---------------------------------------------------------------------------------------------- stabilisers

/** What a stabiliser run needs. */
export interface StabiliserInput {
  readonly objective: 'non-saturating' | 'minimax'
  /** R1 weight gamma (0 turns it off). */
  readonly r1: number
  readonly spectral: boolean
  /** Discriminator learning rate over generator learning rate (two time-scale update rule). */
  readonly ratio: number
  readonly generatorRate: number
  readonly steps: number
  readonly seed: number
}

/** One checkpoint of a stabiliser run. */
export interface StabiliserCheckpoint {
  readonly step: number
  readonly samples: number[][]
  readonly covered: number
  readonly highQuality: number
}

/** A stabiliser run: the data, the mode centres, the checkpoints and the per-round losses. */
export interface StabiliserResult {
  readonly data: number[][]
  readonly centres: number[][]
  readonly checkpoints: StabiliserCheckpoint[]
  readonly generatorLoss: number[]
  readonly discriminatorLoss: number[]
}

/** Train a GAN on the eight-Gaussian ring with the chosen stabilisers and score mode coverage at each checkpoint. */
export function stabiliserRun(input: StabiliserInput, progress: (fraction: number) => void): StabiliserResult {
  const { x, centres } = ring(8, 0)
  const key = (...path: (string | number)[]) => keyFromPath(0, 'gan-stabilisers', input.seed, ...path)
  const generator = generatorNet(LATENT, key('generator'))
  const discriminator = discriminatorNet(2, 1, input.spectral, key('discriminator'))
  const alg = ganAlgorithm({
    generator,
    discriminator,
    generatorOptimizer: adam({ learningRate: input.generatorRate, b1: 0.5 }),
    discriminatorOptimizer: adam({ learningRate: input.generatorRate * input.ratio, b1: 0.5 }),
    noiseDim: LATENT,
    sampleReal: draw(x),
    batchSize: BATCH,
    rounds: input.steps,
    objective: input.objective,
    r1: input.r1,
    // The checkpoints measure the run; the engine's per-round tracking is not needed.
    trackEvery: input.steps + 1,
  })
  const shownZ = normal(key('shown'), [SHOWN, LATENT])
  const { checkpoints, losses } = runWithCheckpoints(
    alg,
    input.steps,
    key('run'),
    (s) => {
      const samples = evaluate(generator, s, 'generator', shownZ)
      const cov = modeCoverage(samples as Tensor, centres, 0.3)
      return { step: s.round, samples: rows(samples), covered: cov.covered, highQuality: cov.highQuality }
    },
    progress,
  )
  return {
    data: rows(x),
    centres,
    checkpoints,
    generatorLoss: losses['generator'] ?? [],
    discriminatorLoss: losses['discriminator'] ?? [],
  }
}

// ---------------------------------------------------------------------------------------------- conditional

/** How the label reaches the discriminator. */
export type Conditioning = 'none' | 'concatenate' | 'projection' | 'auxiliary'

/** What a conditional run needs. */
export interface ConditionalInput {
  readonly conditioning: Conditioning
  readonly generatorRate: number
  readonly steps: number
  readonly seed: number
}

/** One checkpoint of a conditional run: generated points for each requested class. */
export interface ConditionalCheckpoint {
  readonly step: number
  /** samples[k]: points generated with label k. */
  readonly samples: number[][][]
  /** Share of the samples of each class that land within 0.3 of one of that class's two modes. */
  readonly onClass: number[]
  /** How many of each class's two modes hold at least a fifth of that class's samples. */
  readonly modesHit: number[]
}

/** A conditional run: the data, their labels, the checkpoints. */
export interface ConditionalResult {
  readonly data: number[][]
  readonly labels: number[]
  readonly checkpoints: ConditionalCheckpoint[]
}

const CLASSES = 3

/**
 * Train a class-conditional GAN on six Gaussian modes on a ring, mode j labelled j mod 3 (each class owns two opposite
 * modes), with the engine's `ganAlgorithm`. 'none' trains an unconditional GAN. The discriminator's logit is output 0
 * ('concatenate', with the label appended to its input, and 'auxiliary') or output 0 plus output 1 + y ('projection');
 * 'auxiliary' adds the cross-entropy of outputs 1..K against the label for real and generated points (AC-GAN).
 */
export function conditionalRun(input: ConditionalInput, progress: (fraction: number) => void): ConditionalResult {
  const { x, y, centres } = ring(6, 1)
  const labels = y.map((v) => v % CLASSES)
  const yTensor = tensor(labels)
  const key = (...path: (string | number)[]) => keyFromPath(0, 'gan-conditional', input.seed, ...path)
  const mode = input.conditioning
  const labelled = mode !== 'none'
  // With a label the generator takes [z, onehot(y)]; 'concatenate' feeds [x, onehot(y)] to the discriminator, and
  // 'projection' and 'auxiliary' read 1 + K outputs from x alone.
  const generator = generatorNet(labelled ? LATENT + CLASSES : LATENT, key('generator'))
  const discriminator = discriminatorNet(
    mode === 'concatenate' ? 2 + CLASSES : 2,
    mode === 'projection' || mode === 'auxiliary' ? 1 + CLASSES : 1,
    false,
    key('discriminator'),
  )
  const alg = ganAlgorithm({
    generator,
    discriminator,
    generatorOptimizer: adam({ learningRate: input.generatorRate, b1: 0.5 }),
    discriminatorOptimizer: adam({ learningRate: input.generatorRate, b1: 0.5 }),
    noiseDim: LATENT,
    sampleReal: (count, k) => {
      const idx = randint(k, [count], 0, labels.length)
      return { x: take(x, idx, 0), y: take(yTensor, idx, 0) }
    },
    batchSize: BATCH,
    rounds: input.steps,
    objective: 'non-saturating',
    trackEvery: input.steps + 1,
    ...(labelled
      ? {
          classes: CLASSES,
          conditioning: mode as Exclude<Conditioning, 'none'>,
          sampleLabels: (count: number, k: Key) => randint(k, [count], 0, CLASSES),
        }
      : {}),
  })
  const perClass = 80
  const shownZ = normal(key('shown'), [perClass, LATENT])
  const classCentres = Array.from({ length: CLASSES }, (_, k) => centres.filter((_, j) => j % CLASSES === k))
  const { checkpoints } = runWithCheckpoints(
    alg,
    input.steps,
    key('run'),
    (s) => {
      const samples: number[][][] = []
      const onClass: number[] = []
      const modesHit: number[] = []
      for (let k = 0; k < CLASSES; k++) {
        const labs = tensor(Array.from({ length: perClass }, () => k))
        const noise = labelled ? concat([shownZ, oneHot(labs, CLASSES)], 1) : shownZ
        const pts = rows(evaluate(generator, s, 'generator', noise))
        samples.push(pts)
        const near = (c: number[]) => pts.filter((p) => Math.hypot(p[0]! - c[0]!, p[1]! - c[1]!) < 0.3).length
        const counts = classCentres[k]!.map(near)
        onClass.push(counts.reduce((a, b) => a + b, 0) / perClass)
        modesHit.push(counts.filter((c) => c >= 0.2 * perClass).length)
      }
      return { step: s.round, samples, onClass, modesHit }
    },
    progress,
  )
  return { data: rows(x), labels, checkpoints }
}

// ---------------------------------------------------------------------------------------------- cycle consistency

/** What a CycleGAN run needs. */
export interface CycleInput {
  /** Weight of the cycle-consistency loss (0 turns it off). */
  readonly cycle: number
  readonly generatorRate: number
  readonly steps: number
  readonly seed: number
}

/** One checkpoint of a CycleGAN run. */
export interface CycleCheckpoint {
  readonly step: number
  /** G(a) for the shown points of A. */
  readonly translated: number[][]
  /** F(G(a)) for the marked points of A. */
  readonly roundTrip: number[][]
  /** G(a) for the marked points of A. */
  readonly markedImage: number[][]
  /** Mean L1 distance |F(G(a)) - a| over the shown points of A. */
  readonly cycleError: number
}

/** A CycleGAN run: the two domains, the marked points of A and the checkpoints. */
export interface CycleResult {
  readonly domainA: number[][]
  readonly domainB: number[][]
  readonly marked: number[][]
  readonly checkpoints: CycleCheckpoint[]
}

/** Points of domain A: a horizontal bar centred at (0, -1.5), u uniform on [-1, 1], vertical noise 0.05. */
function domainA(k: Key, n: number): Value {
  const [a, b] = split(k, 2) as Key[]
  const u = uniform(a, [n, 1], { low: -1, high: 1 })
  return add(concat([u, mul(normal(b, [n, 1]), 0.05)], 1), tensor([[0, -1.5]]))
}

/** Points of domain B: an arc of radius 1.2 centred at (0, -0.5), angle uniform on [0.15 pi, 0.85 pi], radial noise 0.05. */
function domainB(k: Key, n: number): number[][] {
  const [a, b] = split(k, 2) as Key[]
  const t = toFlat(uniform(a, [n], { low: 0.15 * Math.PI, high: 0.85 * Math.PI }))
  const r = toFlat(normal(b, [n]))
  return Array.from(t, (ti, i) => {
    const rad = 1.2 + 0.05 * r[i]!
    return [rad * Math.cos(ti), -0.5 + rad * Math.sin(ti)]
  })
}

/**
 * Train CycleGAN's two generators (G: A to B, F: B to A) and two least-squares discriminators on unpaired samples of
 * a bar and an arc with the engine's `cycleGanAlgorithm`. Each generator minimises its adversarial loss plus cycle
 * times the summed L1 cycle errors |F(G(a)) - a| + |G(F(b)) - b| (Zhu et al., 2017).
 */
export function cycleRun(input: CycleInput, progress: (fraction: number) => void): CycleResult {
  const key = (...path: (string | number)[]) => keyFromPath(0, 'gan-cycle', input.seed, ...path)
  const A = domainA(keyFromPath(0, 'gan-cycle-data', 0), 300)
  const B = tensor(domainB(keyFromPath(0, 'gan-cycle-data', 1), 300))
  const nets = {
    generatorAB: generatorNet(2, key('gab')),
    generatorBA: generatorNet(2, key('gba')),
    discriminatorA: discriminatorNet(2, 1, false, key('da')),
    discriminatorB: discriminatorNet(2, 1, false, key('db')),
  }
  const alg = cycleGanAlgorithm({
    ...nets,
    sampleA: draw(A),
    sampleB: draw(B),
    optimizers: {
      generator: adam({ learningRate: input.generatorRate, b1: 0.5 }),
      discriminator: adam({ learningRate: input.generatorRate, b1: 0.5 }),
    },
    batchSize: BATCH,
    rounds: input.steps,
    cycleWeight: input.cycle,
    objective: 'least-squares',
    // The discriminators see the current translations only, without CycleGAN's replay pool of 50.
    historySize: 0,
    trackEvery: input.steps + 1,
  })
  const shown = sliceAxis(A, 0, 0, 150)
  const marked = tensor([-0.9, -0.45, 0, 0.45, 0.9].map((u) => [u, -1.5]))
  const { checkpoints } = runWithCheckpoints(
    alg,
    input.steps,
    key('run'),
    (s) => {
      const translated = evaluate(nets.generatorAB, s, 'generatorAB', shown)
      const back = evaluate(nets.generatorBA, s, 'generatorBA', translated)
      const markedImage = evaluate(nets.generatorAB, s, 'generatorAB', marked)
      return {
        step: s.round,
        translated: rows(translated),
        roundTrip: rows(evaluate(nets.generatorBA, s, 'generatorBA', markedImage)),
        markedImage: rows(markedImage),
        cycleError: toFlat(mean(sum(abs(sub(back, shown)), 1)))[0] ?? Number.NaN,
      }
    },
    progress,
  )
  return { domainA: rows(shown), domainB: rows(sliceAxis(B, 0, 0, 150)), marked: rows(marked), checkpoints }
}

// ---------------------------------------------------------------------------------------------- Wasserstein critic

/** How the critic is kept Lipschitz. */
export type Constraint = 'gradient-penalty' | 'spectral' | 'none'

/** What a critic fit needs. */
export interface CriticInput {
  readonly constraint: Constraint
  /** Centre of the generated cloud. */
  readonly centre: readonly [number, number]
  readonly steps: number
  readonly seed: number
}

/** A critic fit: the data, the generated points, the critic on a grid, its estimate over the steps and the exact W1. */
export interface CriticResult {
  readonly data: number[][]
  readonly fake: number[][]
  readonly gridX: number[]
  /** The critic on the grid after the last step, row i at gridX[i] on the second axis. */
  readonly field: number[][]
  /** Steps at which the estimate was taken (from the first, so spectral normalisation has run its power iteration). */
  readonly at: number[]
  /** The critic's estimate E f(real) - E f(fake) on the 100 + 100 points of `exact`, after each step in `at`. */
  readonly estimate: number[]
  /** The exact W1 between 100 real and 100 generated points (optimal transport by `emd`). */
  readonly exact: number
  /** The exact W1 between two disjoint sets of 100 real points: the floor of the sample estimate. */
  readonly floor: number
  /** Mean norm of the critic's input gradient at the generated points after the last step. */
  readonly slope: number
}

const GRID = 28
const EVAL = 100

/**
 * Fit a WGAN critic (the engine's `criticAlgorithm`) to separate the eight-Gaussian ring from a fixed Gaussian cloud
 * (spread 0.4) at `centre`, with the Lipschitz constraint enforced by the WGAN-GP penalty (weight 10), by spectral
 * normalisation of every layer, or not at all. Compares the critic's estimate with the exact W1 from `emd`.
 */
export function criticFit(input: CriticInput, progress: (fraction: number) => void): CriticResult {
  const { x } = ring(8, 0)
  const n = x.shape[0] ?? 400
  const key = (...path: (string | number)[]) => keyFromPath(0, 'wgan-critic', input.seed, ...path)
  const fake = add(mul(normal(keyFromPath(0, 'wgan-critic-fake', 0), [n, 2]), 0.4), tensor([[...input.centre]]))
  const critic = discriminatorNet(2, 1, input.constraint === 'spectral', key('critic'))
  const alg = criticAlgorithm(critic, x, fake, {
    steps: input.steps,
    objective: 'wasserstein',
    gradientPenalty: input.constraint === 'gradient-penalty' ? 10 : 0,
    optimizer: adam({ learningRate: 0.002, b1: 0, b2: 0.9 }),
    batchSize: BATCH,
    // The figure's own estimate below is on 100 + 100 points; the engine's (on all 400 + 400) is only taken at the end.
    every: input.steps,
  })
  const gridX = Array.from({ length: GRID }, (_, i) => -4 + ((i + 0.5) * 8) / GRID)
  const grid = tensor(gridX.flatMap((gy) => gridX.map((gx) => [gx, gy])))
  const at: number[] = []
  const estimate: number[] = []
  const every = Math.max(1, Math.round(input.steps / 50))
  // The estimate on the same 100 + 100 points as the exact W1, so a 1-Lipschitz critic can only fall below it.
  const realEval = sliceAxis(x, 0, 0, EVAL)
  const fakeEval = sliceAxis(fake, 0, 0, EVAL)
  const score = (s: AlternatingState) =>
    (toFlat(mean(evaluate(critic, s, 'critic', realEval)))[0] ?? 0) -
    (toFlat(mean(evaluate(critic, s, 'critic', fakeEval)))[0] ?? 0)
  const tracked: typeof alg = {
    ...alg,
    step: (s, ctx) => {
      const next = alg.step(s, ctx)
      if (next.round % every === 0 || next.round === input.steps) {
        at.push(next.round)
        estimate.push(score(next))
        progress(next.round / input.steps)
      }
      return next
    },
  }
  const final = runAlgorithm(tracked, { maxSteps: input.steps, key: key('run') }).state
  const field = toFlat(evaluate(critic, final, 'critic', grid))
  const slopes = toArray(grad((v: Value) => sum(evaluate(critic, final, 'critic', v)))(fakeEval)) as number[][]
  const realRows = rows(x)
  const fakeRows = rows(fake)
  const w1 = (u: number[][], v: number[][]) => {
    const weights = u.map(() => 1 / u.length)
    return emd(
      weights,
      weights,
      u.map((r) => v.map((q) => Math.hypot(r[0]! - q[0]!, r[1]! - q[1]!))),
    ).cost
  }
  return {
    data: realRows,
    fake: fakeRows,
    gridX,
    field: gridX.map((_, i) => Array.from(field.slice(i * GRID, (i + 1) * GRID))),
    at,
    estimate,
    exact: w1(realRows.slice(0, EVAL), fakeRows.slice(0, EVAL)),
    floor: w1(realRows.slice(0, EVAL), realRows.slice(EVAL, 2 * EVAL)),
    slope: slopes.reduce((acc, r) => acc + Math.hypot(r[0]!, r[1]!), 0) / slopes.length,
  }
}
