/**
 * Stage-worker entry point for the neural-process figure of `bayesian-meta-learning` (see neural-process.ts for the
 * tasks and the model). Parameters cross as nested plain arrays (`toPlain` of sine-meta.ts).
 */
import { foldIn, keyFromPath } from 'omai-engine/random'
import {
  CONTEXT_SIZES,
  meanLogLikelihood,
  networks,
  NOISE,
  predictGp,
  predictNeuralProcess,
  sampleGpTask,
  trainNeuralProcess,
} from './neural-process'
import { toPlain } from './sine-meta'

const TEST_TASKS = 30
const TEST_TARGETS = 30

export interface NpInput {
  readonly steps: number
  readonly seed: number
}

export interface NpResult {
  /** Encoder and decoder parameters, as plain arrays. */
  readonly params: { encoder: unknown; decoder: unknown }
  /** Training loss, averaged over blocks of 25 steps. */
  readonly loss: number[]
  /** Mean log-likelihood per held-out target point at each context size: neural process, exact GP, and the prior. */
  readonly ll: { cnp: number[]; gp: number[]; prior: number }
}

/** Train the neural process, then score it and the exact GP posterior on fresh tasks. */
export function npRun(input: NpInput, progress: (f: number) => void): NpResult {
  const { params, losses } = trainNeuralProcess({ steps: input.steps, batch: 12, rate: 0.005, seed: input.seed }, (f) =>
    progress(0.9 * f),
  )
  const nets = networks(input.seed)
  const max = CONTEXT_SIZES[CONTEXT_SIZES.length - 1] ?? 12
  const tasks = Array.from({ length: TEST_TASKS }, (_, i) =>
    sampleGpTask(foldIn(keyFromPath(input.seed, 71), i), max + TEST_TARGETS),
  )
  const cnp: number[] = []
  const gp: number[] = []
  let prior = 0
  for (const c of CONTEXT_SIZES) {
    let a = 0
    let b = 0
    for (const t of tasks) {
      const context = { x: t.x.slice(0, c), y: t.y.slice(0, c) }
      const tx = t.x.slice(max)
      const ty = t.y.slice(max)
      a += meanLogLikelihood(predictNeuralProcess(nets, params, context, tx), ty)
      b += meanLogLikelihood(predictGp(context, tx), ty)
      if (c === max)
        prior += meanLogLikelihood({ mean: ty.map(() => 0), sd: ty.map(() => Math.sqrt(1 + NOISE * NOISE)) }, ty)
    }
    cnp.push(a / tasks.length)
    gp.push(b / tasks.length)
  }
  const loss: number[] = []
  for (let s = 0; s < losses.length; s += 25) {
    const block = losses.slice(s, s + 25)
    loss.push(block.reduce((x, y) => x + y, 0) / block.length)
  }
  progress(1)
  return {
    params: { encoder: toPlain(params.encoder), decoder: toPlain(params.decoder) },
    loss,
    ll: { cnp, gp, prior: prior / tasks.length },
  }
}
