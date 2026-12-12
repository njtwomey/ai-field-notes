/**
 * A coordinate check, the test Yang et al. (2022) use to validate a parameterisation: train multilayer perceptrons of
 * several widths for a few Adam steps and measure how far each layer's outputs move. It is composed from omai-engine
 * calls (`normal` initial weights, `valueAndGrad` of an `mse` loss, Adam as `scaleByAdam` and `scaleByLearningRate`
 * per layer through `multiTransform`). `mupScales` stands in for a missing omai-engine helper (see
 * OMAI_ENGINE_GAPS.md) that gives each weight matrix its initialisation and learning rate under the standard
 * parameterisation and under µP.
 *
 * The network maps 8 inputs through two ReLU layers of width $n$ to 4 outputs: an input matrix ($8 \times n$), a
 * hidden matrix ($n \times n$) and an output matrix ($n \times 4$), fitted by squared error to random targets on a
 * fixed batch of 64 Gaussian inputs.
 */
import { valueAndGrad } from 'omai-engine/autodiff'
import { mse } from 'omai-engine/losses'
import { applyUpdates, chain, multiTransform, scaleByAdam, scaleByLearningRate } from 'omai-engine/optim'
import { keyFromPath, normal } from 'omai-engine/random'
import { matmul, mul, relu, sub, toFlat, type Value } from 'omai-engine/tensor'

/** The standard parameterisation (SP) or the maximal update parameterisation (µP). */
export type Parameterisation = 'sp' | 'mup'

/** The three kinds of weight matrix, by how their shape grows with the width. */
export type Layer = 'input' | 'hidden' | 'output'
export const LAYERS: readonly Layer[] = ['input', 'hidden', 'output']

const INPUTS = 8
const OUTPUTS = 4
const BATCH = 64

/** Initial standard deviation and Adam learning rate of each kind of matrix. */
export interface LayerScales {
  readonly std: Record<Layer, number>
  readonly learningRate: Record<Layer, number>
}

/**
 * The initialisation and learning rate of each matrix of a network of width `width`, for a base learning rate tuned
 * at `baseWidth`. SP: variance $1/\text{fan-in}$ everywhere and one learning rate. µP (Adam): hidden and output
 * learning rates multiplied by $n_0 / n$, the output variance by $(n_0 / n)^2$ relative to SP at the base width; at
 * $n = n_0$ the two coincide.
 */
export function mupScales(p: Parameterisation, width: number, baseWidth: number, learningRate: number): LayerScales {
  const r = baseWidth / width
  const fanIn = { input: INPUTS, hidden: width, output: width }
  const std = {
    input: Math.sqrt(1 / fanIn.input),
    hidden: Math.sqrt(1 / fanIn.hidden),
    output: p === 'mup' ? Math.sqrt((1 / baseWidth) * r * r) : Math.sqrt(1 / fanIn.output),
  }
  const lr =
    p === 'mup'
      ? { input: learningRate, hidden: learningRate * r, output: learningRate * r }
      : { input: learningRate, hidden: learningRate, output: learningRate }
  return { std, learningRate: lr }
}

/** The input of {@link coordinateCheck}. */
export interface CoordinateCheckInput {
  readonly learningRate: number
  readonly steps: number
  readonly baseWidth: number
  readonly widths: readonly number[]
  readonly seed: number
}

/** Root-mean-square change of each layer's output after the steps, one entry per width. */
export type LayerChanges = Record<Layer, number[]>

/** The check under both parameterisations. */
export interface CoordinateCheckResult {
  readonly input: CoordinateCheckInput
  readonly sp: LayerChanges
  readonly mup: LayerChanges
  /** Root-mean-square of the network's output at initialisation, per width. */
  readonly initialOutput: Record<Parameterisation, number[]>
}

type Weights = Record<Layer, Value>

const rms = (v: Value): number => {
  const a = toFlat(v)
  let s = 0
  for (const x of a) s += x * x
  return Math.sqrt(s / Math.max(1, a.length))
}

/** Train one network for `steps` Adam steps and measure how far each layer's output moved on the batch. */
function changes(p: Parameterisation, width: number, input: CoordinateCheckInput, x: Value, y: Value) {
  const s = mupScales(p, width, input.baseWidth, input.learningRate)
  const shapes: Record<Layer, [number, number]> = {
    input: [INPUTS, width],
    hidden: [width, width],
    output: [width, OUTPUTS],
  }
  let w = Object.fromEntries(
    LAYERS.map((l, i) => [l, mul(normal(keyFromPath(input.seed, width, i), shapes[l]), s.std[l])]),
  ) as Weights
  const forward = (q: Weights) => {
    const h1 = relu(matmul(x, q.input))
    const h2 = relu(matmul(h1, q.hidden))
    return { input: h1, hidden: h2, output: matmul(h2, q.output) }
  }
  const adamAt = (rate: number) => chain(scaleByAdam(0.9, 0.999, 1e-8), scaleByLearningRate(rate))
  const optimiser = multiTransform(
    {
      input: adamAt(s.learningRate.input),
      hidden: adamAt(s.learningRate.hidden),
      output: adamAt(s.learningRate.output),
    },
    { input: 'input', hidden: 'hidden', output: 'output' },
  )
  let state = optimiser.init(w)
  const before = forward(w)
  const lossAndGrad = valueAndGrad((q: Weights) => mse(forward(q).output, y))
  for (let t = 0; t < input.steps; t++) {
    const { grad } = lossAndGrad(w)
    const step = optimiser.update(grad, state, w)
    state = step.state
    w = applyUpdates(w, step.updates) as Weights
  }
  const after = forward(w)
  return {
    moved: Object.fromEntries(LAYERS.map((l) => [l, rms(sub(after[l], before[l]))])) as Record<Layer, number>,
    initialOutput: rms(before.output),
  }
}

/** Run the check at every width under both parameterisations (about 1.5 s for widths 32 to 1024 and 3 steps). */
export function coordinateCheck(
  input: CoordinateCheckInput,
  progress: (fraction: number) => void = () => {},
): CoordinateCheckResult {
  const x = normal(keyFromPath(input.seed, 0, 0), [BATCH, INPUTS])
  const y = normal(keyFromPath(input.seed, 0, 1), [BATCH, OUTPUTS])
  const empty = (): LayerChanges => ({ input: [], hidden: [], output: [] })
  const out = { sp: empty(), mup: empty() }
  const initialOutput: Record<Parameterisation, number[]> = { sp: [], mup: [] }
  const total = 2 * input.widths.length
  let done = 0
  for (const p of ['sp', 'mup'] as const) {
    for (const n of input.widths) {
      const c = changes(p, n, input, x, y)
      for (const l of LAYERS) out[p][l].push(c.moved[l])
      initialOutput[p].push(c.initialOutput)
      done += 1
      progress(done / total)
    }
  }
  return { input, ...out, initialOutput }
}
