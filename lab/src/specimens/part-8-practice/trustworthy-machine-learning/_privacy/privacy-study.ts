/**
 * The differential-privacy specimens' computations, run in `privacy.worker.ts` (omai-engine/learn): seeded releases
 * of a survey's share by the Laplace and analytic Gaussian mechanisms and by randomised response; the total ε of k
 * Gaussian releases under sequential, advanced and Rényi accounting (with Poisson subsampling); and DP-SGD training one
 * small MLP per noise multiplier on the moons data, with test accuracy and ε at checkpoints.
 */
import { generate } from 'omai-engine/data'
import { moons } from 'omai-engine/datasets'
import {
  advancedComposition,
  analyticGaussianScale,
  DEFAULT_RDP_ORDERS,
  dpSgdAlgorithm,
  gaussianMechanism,
  laplaceMechanism,
  randomisedResponse,
  randomisedResponseEstimate,
  rdpToDp,
  subsampledGaussianRdp,
} from 'omai-engine/learn'
import { binaryCrossEntropyWithLogits } from 'omai-engine/losses'
import { mlp, Tanh } from 'omai-engine/nn'
import { adam, fminbound } from 'omai-engine/optim'
import { foldIn, keyFromPath } from 'omai-engine/random'
import { item, toFlat } from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'

// ── 1 · ε against utility ────────────────────────────────────────────────────────────────────────────────────────────

export const MECHANISMS = ['Laplace (central)', 'analytic Gaussian (central)', 'randomised response (local)'] as const

export type Survey = { n: number; share: number; delta: number; releases: number }

/** The survey's answers: the first round(share · n) people say yes. */
const answers = (s: Survey): number[] => {
  const ones = Math.round(s.share * s.n)
  return Array.from({ length: s.n }, (_, i) => (i < ones ? 1 : 0))
}

/** `releases` seeded releases of the share of yes by mechanism m at ε (the mean query has sensitivity 1/n). */
function releasesOf(s: Survey, m: number, epsilon: number, stream: string): number[] {
  const bits = answers(s)
  const truth = bits.reduce((a, b) => a + b, 0) / s.n
  const root = keyFromPath(0, stream, m)
  return Array.from({ length: s.releases }, (_, r) => {
    const key = foldIn(root, r)
    if (m === 0) return item(laplaceMechanism(key, [truth], { sensitivity: 1 / s.n, epsilon }))
    if (m === 1) return item(gaussianMechanism(key, [truth], { sensitivity: 1 / s.n, epsilon, delta: s.delta }))
    return randomisedResponseEstimate(randomisedResponse(key, bits, epsilon), epsilon)
  })
}

export type SweepInput = Survey & { kind: 'sweep'; eps: number[] }
export type DrawsInput = Survey & { kind: 'draws'; epsilon: number }

/** The RMSE of each mechanism's releases at every ε of the grid. */
export function sweep(input: SweepInput, progress?: (f: number) => void): number[][] {
  const truth = Math.round(input.share * input.n) / input.n
  return MECHANISMS.map((_, m) => {
    const row = input.eps.map((e, k) => {
      const v = releasesOf(input, m, e, `dp-utility-${k}`)
      return Math.sqrt(v.reduce((a, x) => a + (x - truth) ** 2, 0) / v.length)
    })
    progress?.((m + 1) / MECHANISMS.length)
    return row
  })
}

/** Each mechanism's releases at one ε. */
export const draws = (input: DrawsInput): number[][] =>
  MECHANISMS.map((_, m) => releasesOf(input, m, input.epsilon, 'dp-draws'))

// ── 2 · Composition ──────────────────────────────────────────────────────────────────────────────────────────────────

export type CompositionInput = { kind: 'composition'; sigma: number; q: number; delta: number; ks: number[] }
export type CompositionCurves = { sequential: number[]; advanced: number[]; rdpFull: number[]; rdp: number[] }

/**
 * The ε of one Gaussian release with noise σ (sensitivity 1) at δ, by its exact privacy profile: the ε at which the
 * analytic Gaussian mechanism needs exactly σ, found by bounded minimisation over log ε.
 */
function gaussianEpsilon(sigma: number, delta: number): number {
  const gap = (logEps: number) =>
    (Math.log(analyticGaussianScale({ sensitivity: 1, epsilon: Math.exp(logEps), delta })) - Math.log(sigma)) ** 2
  return Math.exp(fminbound(gap, { bounds: [Math.log(1e-5), Math.log(1e3)], tol: 1e-7 }).x)
}

/** Total ε after k releases under each accounting, at a fixed total δ. */
export function composition(input: CompositionInput): CompositionCurves {
  const { sigma, q, delta, ks } = input
  const rdpAt = (rate: number, k: number) =>
    rdpToDp(DEFAULT_RDP_ORDERS, subsampledGaussianRdp(rate, sigma, k), delta).epsilon
  return {
    // Every release charged its own ε₀ at δ/k.
    sequential: ks.map((k) => k * gaussianEpsilon(sigma, delta / k)),
    // Each release at δ/2k plus slack δ/2.
    advanced: ks.map(
      (k) =>
        advancedComposition({ epsilon: gaussianEpsilon(sigma, delta / (2 * k)), delta: delta / (2 * k) }, k, delta / 2)
          .epsilon,
    ),
    rdpFull: ks.map((k) => rdpAt(1, k)),
    rdp: ks.map((k) => rdpAt(q, k)),
  }
}

// ── 3 · DP-SGD ───────────────────────────────────────────────────────────────────────────────────────────────────────

export type DpSetup = {
  n: number
  noise: number
  seed: number
  sigmas: number[]
  steps: number
  batch: number
  clip: number
}
export type DpInput = DpSetup & { kind: 'train' }

export type DpRun = {
  noiseMultiplier: number
  /** The checkpoint steps (0 first). */
  at: number[]
  accuracy: number[]
  epsilon: number[]
  /** The minibatch loss at every step. */
  loss: number[]
}

const CHECKPOINTS = 30

/** One 2 → 16 → 1 tanh MLP per noise multiplier, from the same initial weights, trained by DP-SGD with Adam. */
export function trainStudy(s: DpInput, progress?: (f: number) => void): DpRun[] {
  const data = (name: string, n: number) =>
    generate(moons, { knobs: { n, noise: s.noise }, key: keyFromPath(s.seed, name) }).data
  const train = data('dp-train', s.n)
  const test = data('dp-test', 1000)
  const yTrain = Array.from(toFlat(train.y), (v) => [v])
  const yTest = Array.from(toFlat(test.y))
  const every = Math.max(1, Math.round(s.steps / CHECKPOINTS))
  const total = s.sigmas.length * s.steps
  return s.sigmas.map((sigma, j) => {
    const model = mlp([2, 16, 1], { activation: () => new Tanh(), key: keyFromPath(s.seed, 'dp-init') })
    const alg = dpSgdAlgorithm(
      model,
      { x: train.x, y: yTrain },
      {
        loss: (out, target) => binaryCrossEntropyWithLogits(out, target),
        optimizer: adam({ learningRate: 0.05 }),
        sampleRate: Math.min(1, s.batch / s.n),
        clipNorm: s.clip,
        noiseMultiplier: sigma,
        steps: s.steps,
        delta: 1 / (10 * s.n),
      },
    )
    const run: DpRun = { noiseMultiplier: sigma, at: [], accuracy: [], epsilon: [], loss: [] }
    for (const { state, t } of iterate(alg, { maxSteps: s.steps, seed: s.seed })) {
      if (t > 0) run.loss.push(state.loss)
      if (t % every === 0 || t === s.steps) {
        const z = toFlat(model.apply(state.params, test.x))
        let correct = 0
        z.forEach((v, i) => {
          if ((v > 0 ? 1 : 0) === yTest[i]) correct++
        })
        run.at.push(t)
        run.accuracy.push(correct / yTest.length)
        run.epsilon.push(t === 0 ? 0 : state.epsilon)
      }
      if (t % 20 === 0) progress?.((j * s.steps + t) / total)
    }
    return run
  })
}
