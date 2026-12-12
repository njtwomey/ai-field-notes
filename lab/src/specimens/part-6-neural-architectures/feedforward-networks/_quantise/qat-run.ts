/**
 * The quantisation-aware training specimen's run, composed from omai-engine calls: a ReLU `mlp` trained in floating
 * point by full-batch Adam on `binaryCrossEntropyWithLogits`, then at each bit width its weight matrices are rounded
 * once to signed b-bit integers with one symmetric scale per matrix (post-training quantisation, `quantParams` and
 * `fakeQuantise` as the forward rounding), and separately fine-tuned with fake-quantised weights, whose gradient is
 * the straight-through estimator, before rounding the same way (QAT). Biases stay in floating point. Plain arrays
 * only, so the run crosses from the worker as it is.
 */
import { accuracyScore } from 'omai-engine/metrics'
import { binaryCrossEntropyWithLogits } from 'omai-engine/losses'
import { fakeQuantise, mlp, quantParams, type Params } from 'omai-engine/nn'
import { adam, minimizer } from 'omai-engine/optim'
import { keyFromPath } from 'omai-engine/random'
import { reshape, tensor, toFlat, treeMap, treePaths, type Value } from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'
import { mlpData, type MlpDataSpec } from '../../_shared/mlp-run'

/** The bit widths compared. */
export const BITS = [2, 3, 4, 5, 6] as const

/** What one run needs (plain data, so it crosses to the worker). */
export interface QatRunInput {
  readonly data: MlpDataSpec
  readonly width: number
  readonly depth: number
  readonly steps: number
  readonly stepSize: number
  readonly qatSteps: number
  readonly qatStepSize: number
  readonly seed: number
}

/** The weights at one fine-tuning checkpoint, each divided by its own matrix's quantiser step. */
export interface QatShot {
  readonly step: number
  readonly units: number[]
}

/** One bit width: training accuracy after rounding once (PTQ) and after fine-tuning (QAT), and the fine-tuning. */
export interface QatBits {
  readonly bits: number
  readonly ptq: number
  readonly qat: number
  readonly qmin: number
  readonly qmax: number
  /** The loss of the quantised network at every fine-tuning step (step 0 is the PTQ network). */
  readonly step: number[]
  readonly loss: number[]
  /** About 100 checkpoints of the weights in units of their step. */
  readonly shots: QatShot[]
}

/** The finished run. */
export interface QatRun {
  readonly input: QatRunInput
  /** The floating-point training loss per step. */
  readonly step: number[]
  readonly loss: number[]
  /** The floating-point network's training accuracy. */
  readonly accuracy: number
  readonly results: QatBits[]
}

/** The parameters with every weight matrix fake-quantised to `bits` (one symmetric scale per matrix). */
const fakeQuantised = (p: Params, bits: number): Params =>
  treeMap((w: Value) => (w.shape.length === 2 ? fakeQuantise(w, quantParams(w, { bits })) : w), p) as Params

/** Every weight divided by its own matrix's quantiser step at `bits`. */
function inSteps(p: Params, bits: number): number[] {
  const out: number[] = []
  for (const w of Object.values(treePaths(p))) {
    if (w.shape.length !== 2) continue
    const s = quantParams(w, { bits }).scale[0] ?? 1
    for (const v of toFlat(w)) out.push(v / s)
  }
  return out
}

/** Train in floating point, then quantise at each bit width; yields the share done and returns the run. */
export function* qatRun(input: QatRunInput): Generator<number, QatRun> {
  const data = mlpData(input.data)
  const x = tensor(data.x)
  const y = reshape(tensor(data.y), [data.y.length, 1])
  const net = mlp([2, ...Array.from({ length: input.depth }, () => input.width), 1], {
    key: keyFromPath(input.seed, 'lab-qat'),
  })
  const loss = (p: Params): Value => binaryCrossEntropyWithLogits(net.apply(p, x), y)
  const accuracy = (p: Params): number =>
    accuracyScore(
      data.y,
      Array.from(toFlat(net.apply(p, x)), (z) => (z > 0 ? 1 : 0)),
    ).estimate.value
  const total = input.steps + BITS.length * input.qatSteps
  const every = Math.max(1, Math.round(total / 200))
  let done = 0

  const step: number[] = []
  const lossCurve: number[] = []
  let params = net.params as Params
  for (const s of iterate(
    minimizer((p) => loss(p as Params), params, adam({ learningRate: input.stepSize })),
    {
      seed: 0,
      maxSteps: input.steps,
    },
  )) {
    step.push(s.t)
    lossCurve.push(s.state.value)
    params = s.state.params as Params
    if (s.t > 0 && ++done % every === 0) yield done / total
  }
  const float = params

  const results: QatBits[] = []
  for (const bits of BITS) {
    const qp = quantParams([1], { bits })
    const ptq = accuracy(fakeQuantised(float, bits))
    const keep = Math.max(1, Math.ceil(input.qatSteps / 100))
    const out: QatBits = { bits, ptq, qat: Number.NaN, qmin: qp.qmin, qmax: qp.qmax, step: [], loss: [], shots: [] }
    let tuned = float
    for (const s of iterate(
      minimizer((p) => loss(fakeQuantised(p as Params, bits)), float, adam({ learningRate: input.qatStepSize })),
      { seed: 0, maxSteps: input.qatSteps },
    )) {
      tuned = s.state.params as Params
      out.step.push(s.t)
      out.loss.push(s.state.value)
      if (s.t % keep === 0 || s.t === input.qatSteps) out.shots.push({ step: s.t, units: inSteps(tuned, bits) })
      if (s.t > 0 && ++done % every === 0) yield done / total
    }
    results.push({ ...out, qat: accuracy(fakeQuantised(tuned, bits)) })
  }
  return { input, step, loss: lossCurve, accuracy: accuracy(float), results }
}
