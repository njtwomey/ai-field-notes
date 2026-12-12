/**
 * The normalising-flow explorer's training run, in the site's stage worker: a RealNVP flow of K affine coupling layers
 * (the engine's `blocks.AffineCoupling`, alternating which coordinate is kept, each conditioner two hidden layers of
 * 24 ReLU units with its output layer zeroed so the flow starts as the identity) trained by maximum likelihood with
 * Adam on a 2-D dataset of 400 points. It returns the negative log-likelihood over training and the final flow's
 * density on a grid, samples x = f⁻¹(z) and the data after each layer.
 */
import { valueAndGrad } from 'omai-engine/autodiff'
import { generate } from 'omai-engine/data'
import { gaussianRing, moons, pinwheel, spirals } from 'omai-engine/datasets'
import { blocks, mlp, type Params } from 'omai-engine/nn'
import { adam, applyUpdates, chain, clipByGlobalNorm } from 'omai-engine/optim'
import { foldIn, keyFromPath, normal, randint } from 'omai-engine/random'
import {
  add,
  exp,
  item,
  mean,
  mul,
  neg,
  square,
  sub,
  sum,
  take,
  tensor,
  type Tensor,
  toArray,
  toFlat,
  treeMap,
  type Value,
  zerosLike,
} from 'omai-engine/tensor'

/** The training sets. */
export type FlowDataset = 'moons' | 'ring' | 'pinwheel' | 'spirals'

/** What one run needs. */
export interface FlowInput {
  readonly dataset: FlowDataset
  readonly layers: number
  readonly steps: number
  readonly seed: number
}

/** The run: the data, the grid, the NLL over training and the final flow's density, samples and layers. */
export interface FlowResult {
  readonly box: number
  readonly gridX: number[]
  readonly data: number[][]
  readonly nll: { readonly step: number[]; readonly value: number[] }
  /** p(x) at each grid point, row i at gridX[i] on the second axis. */
  readonly density: number[][]
  /** x = f⁻¹(z) for z ~ N(0, I). */
  readonly samples: number[][]
  /** The data after 0, 1, …, K layers (layer K is the base space). */
  readonly layers: number[][][]
}

const N = 400
const HIDDEN = 24
const RATE = 0.003
const BATCH = 128
const GRID = 36
const SAMPLES = 300
const LOG_2PI = Math.log(2 * Math.PI)

/** The 2-D dataset. */
function dataset(name: FlowDataset) {
  const key = keyFromPath(0, 'flow', name)
  if (name === 'moons') return generate(moons, { knobs: { n: N, noise: 0.08 }, key })
  if (name === 'ring') return generate(gaussianRing, { knobs: { n: N }, key })
  if (name === 'pinwheel') return generate(pinwheel, { knobs: { n: N, arms: 4, noise: 0.05 }, key })
  return generate(spirals, { knobs: { n: N, arms: 2, noise: 0.04 }, key })
}

/** Trains the flow and returns the NLL over training and the final flow's density, samples and layers. */
export function trainFlow(input: FlowInput, progress: (fraction: number) => void): FlowResult {
  const x = dataset(input.dataset).data.x as Tensor
  const points = toArray(x) as number[][]
  const extent = Math.max(...points.flat().map(Math.abs))
  const box = Math.ceil(extent * 1.2 * 2) / 2
  const gridX = Array.from({ length: GRID }, (_, i) => -box + ((i + 0.5) * 2 * box) / GRID)
  const grid = tensor(gridX.flatMap((gy) => gridX.map((gx) => [gx, gy])))

  const key = (...path: (string | number)[]) => keyFromPath(0, 'flow', input.seed, ...path)
  const couplings = Array.from(
    { length: input.layers },
    (_, k) => new blocks.AffineCoupling(mlp([2, HIDDEN, HIDDEN, 4], { key: key('layer', k) }), 2, { parity: k % 2 }),
  )
  // Each conditioner's output layer starts at zero, so every coupling starts as the identity.
  const last = String(2 * 2)
  const start: Params[] = couplings.map((c) => {
    const p = c.params
    const cond = p['conditioner'] as Params
    return { ...p, conditioner: { ...cond, [last]: treeMap(zerosLike, cond[last] as Params) } }
  })

  /** The data side to the base side, with each layer's output and the summed log |det J|. */
  const forward = (ps: Params[], v: Value) => {
    const outs = [v]
    let logDet: Value = tensor(0)
    let h = v
    couplings.forEach((c, k) => {
      const r = c.apply(ps[k] as Params, h)
      h = r.output
      logDet = add(logDet, r.logDet)
      outs.push(h)
    })
    return { z: h, logDet, outs }
  }
  /** log p(x) = log N(f(x); 0, I) + Σ log |det J|. */
  const logDensity = (ps: Params[], v: Value): Value => {
    const { z, logDet } = forward(ps, v)
    return add(sub(mul(sum(square(z), -1), -0.5), LOG_2PI), logDet)
  }
  const sample = (ps: Params[], z: Value): Value => {
    let h = z
    for (let k = couplings.length - 1; k >= 0; k--)
      h = (couplings[k] as blocks.AffineCoupling).inverse(ps[k] as Params, h).output
    return h
  }

  const optimizer = chain(clipByGlobalNorm(50), adam({ learningRate: RATE }))
  let params = start
  let opt = optimizer.init(params)
  const nll = { step: [] as number[], value: [] as number[] }
  const record = (t: number) => {
    nll.step.push(t)
    nll.value.push(-item(mean(logDensity(params, x))))
  }
  const recordEvery = Math.max(1, Math.floor(input.steps / 50))
  record(0)
  for (let t = 1; t <= input.steps; t++) {
    const batch = take(x, randint(key('batch', t), [Math.min(BATCH, N)], 0, N), 0)
    const { grad } = valueAndGrad((p: Params[]) => neg(mean(logDensity(p, batch))))(params)
    const { updates, state } = optimizer.update(grad, opt, params)
    params = applyUpdates(params, updates) as Params[]
    opt = state
    if (t % recordEvery === 0 || t === input.steps) {
      record(t)
      progress(t / input.steps)
    }
  }
  const density = toFlat(exp(logDensity(params, grid)))
  return {
    box,
    gridX,
    data: points,
    nll,
    density: gridX.map((_, i) => Array.from(density.slice(i * GRID, (i + 1) * GRID))),
    samples: toArray(sample(params, normal(foldIn(key('base'), 0), [SAMPLES, 2]))) as number[][],
    layers: forward(params, x).outs.map((v) => toArray(v) as number[][]),
  }
}
