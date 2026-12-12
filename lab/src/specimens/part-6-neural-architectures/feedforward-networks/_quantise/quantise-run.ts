/**
 * The quantisation study of the trained-network figure, composed from omai-engine calls: a ReLU MLP (`mlp`) trained
 * on a two-class set by full-batch Adam (`minimizer` stepped by `iterate`) on the binary cross-entropy of one logit,
 * then every weight matrix (biases stay in floating point) quantised at 2 to 8 bits with symmetric quantisers four
 * ways: round to nearest per tensor and per output row (`quantParams`, `quantise`, `dequantise`), `gptq` and `awq`
 * (calibrated on each layer's inputs in the floating-point network). For each it keeps the training accuracy of the
 * quantised network and the SQNR of all its weights (`quantisationError`). Plain arrays only, so the run crosses from
 * the worker as it is.
 */
import { generate } from 'omai-engine/data'
import { circles, moons, spirals, xor } from 'omai-engine/datasets'
import { binaryCrossEntropyWithLogits } from 'omai-engine/losses'
import {
  awq,
  dequantise,
  gptq,
  Linear,
  mlp,
  quantisationError,
  quantise,
  quantParams,
  type Params,
} from 'omai-engine/nn'
import { adam, minimizer } from 'omai-engine/optim'
import { keyFromPath } from 'omai-engine/random'
import { equal, greater, item, mean, reshape, tensor, toArray, toFlat, type Value } from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'

export type StudyData = 'moons' | 'circles' | 'xor' | 'spirals'
export type QuantisationMethod = 'per-tensor' | 'per-channel' | 'gptq' | 'awq'
export const QUANTISATION_METHODS: readonly QuantisationMethod[] = ['per-tensor', 'per-channel', 'gptq', 'awq']
export const STUDY_DATA: Record<StudyData, string> = {
  moons: 'two moons',
  circles: 'two circles',
  xor: 'XOR',
  spirals: 'two spirals',
}

/** What one study needs (plain data, so it crosses to the worker). */
export interface QuantStudyInput {
  readonly data: StudyData
  readonly width: number
  readonly depth: number
  readonly steps: number
  readonly stepSize: number
  readonly seed: number
  readonly bits: readonly number[]
}

export interface QuantStudyResult {
  readonly bits: number
  readonly accuracy: Record<QuantisationMethod, number>
  readonly sqnr: Record<QuantisationMethod, number>
}

export interface QuantStudyRun {
  readonly input: QuantStudyInput
  readonly step: number[]
  readonly loss: number[]
  /** The floating-point network's training accuracy. */
  readonly accuracy: number
  /** The number of weights quantised (biases left out). */
  readonly weights: number
  readonly results: QuantStudyResult[]
}

/** The two-class sets of the lab's classification cases (200 points each, one fixed draw per name). */
export function studyData(name: StudyData): { x: number[][]; y: number[] } {
  const key = keyFromPath(0, 'lab-quantise-study-data', name)
  const d =
    name === 'moons'
      ? generate(moons, { knobs: { n: 200, noise: 0.15 }, key })
      : name === 'circles'
        ? generate(circles, { knobs: { n: 200, noise: 0.08, factor: 0.5 }, key })
        : name === 'xor'
          ? generate(xor, { knobs: { n: 200, noise: 0.45 }, key })
          : generate(spirals, { knobs: { n: 200, noise: 0.03, arms: 2 }, key })
  return { x: toArray(d.data.x) as number[][], y: toFlat(d.data.y) }
}

/** Train the network, then quantise it at every bit width four ways; yields the share done. */
export function* quantisationStudy(input: QuantStudyInput): Generator<number, QuantStudyRun> {
  const data = studyData(input.data)
  const X = tensor(data.x)
  const Y = tensor(data.y)
  const n = data.x.length
  const model = mlp([2, ...new Array<number>(input.depth).fill(input.width), 1], {
    key: keyFromPath(input.seed, 'lab-quantise-study-model'),
  })
  const logits = (q: Params) => reshape(model.apply(q, X), [n])
  const loss = (q: Params) => binaryCrossEntropyWithLogits(logits(q), Y)
  const accuracyOf = (q: Params) => item(mean(equal(greater(logits(q), 0), Y)))
  const total = input.steps + input.bits.length
  const every = Math.max(1, Math.floor(input.steps / 200))

  // Training: full-batch Adam, the loss kept about 200 times.
  const step: number[] = []
  const lossCurve: number[] = []
  let params = model.params
  const it = iterate(
    minimizer((q) => loss(q as Params), params, adam({ learningRate: input.stepSize })),
    {
      seed: 0,
      maxSteps: input.steps,
    },
  )
  for (const r of it) {
    params = r.state.params as Params
    const k = r.t + 1
    if (k % every === 0 || k === input.steps) {
      step.push(k)
      lossCurve.push(r.state.value)
    }
    if (k % 50 === 0) yield k / total
  }
  const accuracy = accuracyOf(params)

  // Every linear layer: its index, weight [out, in] and its inputs in the floating-point network.
  const linears: { index: number; weight: Value; inputs: Value }[] = []
  let h: Value = X
  model.layers.forEach((layer, i) => {
    const own = (params[String(i)] ?? {}) as Params
    if (layer instanceof Linear) linears.push({ index: i, weight: own['weight'] as Value, inputs: h })
    h = layer.apply(own, h)
  })
  const weights = linears.reduce((a, l) => a + (l.weight.shape[0] ?? 0) * (l.weight.shape[1] ?? 0), 0)
  const original = linears.flatMap((l) => toFlat(l.weight))

  const quantiseLayer = (method: QuantisationMethod, w: Value, x: Value, bits: number): Value => {
    if (method === 'gptq') return gptq(w, x, { bits, symmetric: true }).weight
    if (method === 'awq') return awq(w, x, { bits, symmetric: true }).weight
    const qp = quantParams(w, { bits, symmetric: true, ...(method === 'per-channel' ? { axis: 0 } : {}) })
    return dequantise(quantise(w, qp), qp)
  }
  const results: QuantStudyResult[] = []
  for (const [b, bits] of input.bits.entries()) {
    const accuracyBy = {} as Record<QuantisationMethod, number>
    const sqnrBy = {} as Record<QuantisationMethod, number>
    for (const method of QUANTISATION_METHODS) {
      const replaced: Record<string, Params> = {}
      const all: number[] = []
      for (const l of linears) {
        const wq = quantiseLayer(method, l.weight, l.inputs, bits)
        replaced[String(l.index)] = { ...(params[String(l.index)] as Params), weight: wq }
        all.push(...toFlat(wq))
      }
      accuracyBy[method] = accuracyOf({ ...params, ...replaced })
      sqnrBy[method] = quantisationError(original, all).sqnr
    }
    results.push({ bits, accuracy: accuracyBy, sqnr: sqnrBy })
    yield (input.steps + b + 1) / total
  }
  return { input, step, loss: lossCurve, accuracy, weights, results }
}
