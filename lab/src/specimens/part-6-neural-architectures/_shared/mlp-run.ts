/**
 * The MLP specimen's training run, composed from omai-engine calls: a 2-d classification set from omai's generators
 * (two spirals, XOR, two moons, two circles), an `mlp` 2 → w → w → 1 with tanh units on
 * `binaryCrossEntropyWithLogits`, trained on the whole set by Adam (`minimizer`) or L-BFGS (`lbfgsAlgorithm`). The
 * run keeps the loss and gradient norm of every step and the flat parameters at about 120 checkpoints; the page
 * rebuilds the network from a flat vector with {@link mlpNetwork}. Plain arrays only, so the run crosses from the
 * worker as it is.
 */
import { generate } from 'omai-engine/data'
import { circles, moons, spirals, xor } from 'omai-engine/datasets'
import { binaryCrossEntropyWithLogits } from 'omai-engine/losses'
import { mlp, Tanh, type Module, type Params } from 'omai-engine/nn'
import { adam, lbfgsAlgorithm, minimizer } from 'omai-engine/optim'
import { keyFromPath } from 'omai-engine/random'
import { ravel, reshape, tensor, toArray, toFlat, type Value } from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'

/** The classification sets. */
export type MlpDataName = 'spirals' | 'xor' | 'moons' | 'circles'

/** Each set's label and default size and noise (the noise is the generator's `noise` knob). */
export const MLP_DATA: Readonly<Record<MlpDataName, { label: string; n: number; noise: number; maxNoise: number }>> = {
  spirals: { label: 'two spirals', n: 200, noise: 0.04, maxNoise: 1 },
  xor: { label: 'XOR', n: 200, noise: 0.45, maxNoise: 1 },
  moons: { label: 'two moons', n: 200, noise: 0.12, maxNoise: 1 },
  circles: { label: 'two circles', n: 200, noise: 0.08, maxNoise: 1 },
}

/** The data of a run: the set, its size and its noise. */
export interface MlpDataSpec {
  readonly name: MlpDataName
  readonly n: number
  readonly noise: number
}

/** The points [n][2] and their labels 0 or 1, from the generator with a fixed key per set. */
export function mlpData(spec: MlpDataSpec): { x: number[][]; y: number[] } {
  const key = keyFromPath(0, 'lab/nn-data', spec.name)
  const knobs = { n: spec.n, noise: spec.noise }
  const data =
    spec.name === 'spirals'
      ? generate(spirals, { knobs: { ...knobs, arms: 2, turns: 1.25 }, key }).data
      : spec.name === 'xor'
        ? generate(xor, { knobs, key }).data
        : spec.name === 'moons'
          ? generate(moons, { knobs, key }).data
          : generate(circles, { knobs: { ...knobs, factor: 0.5 }, key }).data
  return { x: toArray(data.x) as number[][], y: Array.from(toFlat(data.y)) }
}

/** Adam with a step size on the whole set, or L-BFGS with its memory. */
export type MlpMethod =
  { readonly method: 'adam'; readonly stepSize: number } | { readonly method: 'lbfgs'; readonly memory: number }

/** What one run needs (plain data, so it crosses to the worker). */
export interface MlpRunInput {
  readonly data: MlpDataSpec
  readonly width: number
  readonly method: MlpMethod
  readonly steps: number
  readonly seed: number
}

/** One checkpoint: the step and the flat parameters. */
export interface MlpCheckpoint {
  readonly step: number
  readonly theta: number[]
}

/** The finished run. */
export interface MlpRun {
  readonly input: MlpRunInput
  /** The loss and gradient norm of every step taken, step 0 the initial network. */
  readonly step: number[]
  readonly loss: number[]
  readonly gradNorm: number[]
  readonly checkpoints: MlpCheckpoint[]
  /** Why the run stopped: `completed` (all steps), `converged`, or the optimiser's status. */
  readonly stop: string
}

/** The network for a hidden width, and the rebuild of its parameters from a flat vector (the order of `ravel`). */
export function mlpNetwork(width: number): { net: Module; unravel: (flat: ArrayLike<number>) => Params } {
  const net = mlp([2, width, width, 1], { activation: () => new Tanh(), key: keyFromPath(0, 'lab-mlp-template') })
  return { net, unravel: ravel(net.params as Params).unravel }
}

/** Train the network; yields the share done and returns the run. */
export function* mlpRun(input: MlpRunInput): Generator<number, MlpRun> {
  const data = mlpData(input.data)
  const x = tensor(data.x)
  const y = reshape(tensor(data.y), [data.y.length, 1])
  const net = mlp([2, input.width, input.width, 1], {
    activation: () => new Tanh(),
    key: keyFromPath(input.seed, 'lab-mlp'),
  })
  const loss = (p: Params): Value => binaryCrossEntropyWithLogits(net.apply(p, x), y)
  const p0 = net.params as Params
  const steps = Math.max(1, input.steps)
  const every = Math.max(1, Math.ceil(steps / 120))
  const out: MlpRun = { input, step: [], loss: [], gradNorm: [], checkpoints: [], stop: 'completed' }
  const record = (t: number, value: number, gradNorm: number, theta: () => number[], last: boolean) => {
    out.step.push(t)
    out.loss.push(value)
    out.gradNorm.push(gradNorm)
    if (t % every === 0 || last) out.checkpoints.push({ step: t, theta: theta() })
  }
  let stop = 'completed'
  if (input.method.method === 'lbfgs') {
    for (const s of iterate(
      lbfgsAlgorithm((p) => loss(p as Params), p0, { memory: input.method.memory }),
      {
        seed: 0,
        maxSteps: steps,
      },
    )) {
      const g = s.state.grad
      let gg = 0
      for (let i = 0; i < g.length; i++) gg += (g[i] ?? 0) ** 2
      const last = s.status !== undefined || s.t >= steps
      if (s.status !== undefined) stop = s.status
      record(s.t, s.state.value, Math.sqrt(gg), () => Array.from(s.state.x), last)
      if (s.t % every === 0) yield s.t / steps
    }
  } else {
    for (const s of iterate(
      minimizer((p) => loss(p as Params), p0, adam({ learningRate: input.method.stepSize })),
      {
        seed: 0,
        maxSteps: steps,
      },
    )) {
      const last = s.status !== undefined || s.t >= steps
      if (s.status !== undefined) stop = s.status
      record(s.t, s.state.value, s.state.gradNorm, () => Array.from(ravel(s.state.params as Params).flat), last)
      if (s.t % every === 0) yield s.t / steps
    }
  }
  return { ...out, stop }
}
