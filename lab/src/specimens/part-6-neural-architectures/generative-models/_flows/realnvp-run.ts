/**
 * RealNVP trained on 2-d data, composed from omai-engine's nn coupling blocks, autodiff and optimisers (the
 * figure-specific run, gap TR-2): alternating affine coupling layers (`blocks.AffineCoupling`, log-scales bounded
 * by tanh), each conditioner a ReLU MLP with its output layer zeroed so the flow starts as the identity and the
 * density as the standard normal; Adam on minibatches of the negative log-likelihood, gradients clipped to norm 50.
 * At checkpoints it keeps the model density on a grid, samples from fixed base draws and 500 followed data points
 * after every layer. Plain arrays only, so the run crosses from the worker as it is.
 */
import { valueAndGrad } from 'omai-engine/autodiff'
import { generate } from 'omai-engine/data'
import { gaussianMixtureDensity, gaussianRing, moons, pinwheel, spirals } from 'omai-engine/datasets'
import { blocks, mlp, ReLU, type Params } from 'omai-engine/nn'
import { adam, applyUpdates, chain, clipByGlobalNorm } from 'omai-engine/optim'
import { keyFromPath, normal, randint } from 'omai-engine/random'
import {
  add,
  mean,
  mul,
  neg,
  square,
  sub,
  sum,
  take,
  tensor,
  type Tensor,
  toFlat,
  treeMap,
  type Value,
  zerosLike,
} from 'omai-engine/tensor'

export type FlowData = 'moons' | 'ring' | 'pinwheel' | 'spirals'

/** What one run needs (plain data, so it crosses to the worker). */
export interface RealNvpInput {
  readonly data: FlowData
  readonly layers: number
  readonly width: number
  readonly steps: number
  readonly rate: number
  readonly seed: number
}

/** One checkpoint. */
export interface RealNvpCheckpoint {
  /** The updates applied when it was taken. */
  readonly step: number
  /** Model density p(x) on the grid, row-major in (y, x): g² values. */
  readonly density: number[]
  /** Samples from the same base draws at every checkpoint, row-major [samples, 2]. */
  readonly samples: number[]
  /** The followed data points after each layer, from the data (entry 0) to the base (entry K), each [m, 2]. */
  readonly layers: number[][]
}

/** The finished run. */
export interface RealNvpRun {
  readonly steps: number
  /** The half-width b of the grid's square [−b, b]²: 1.2 times the data's largest |x|, up to a multiple of 0.5. */
  readonly box: number
  /** The grid's cell centres along each axis. */
  readonly gridX: number[]
  /** The labels of the followed points. */
  readonly layerLabels: number[]
  /** The model's NLL per point on the followed points, about every fiftieth of the run. */
  readonly nll: { readonly step: number[]; readonly value: number[] }
  /** The true density's NLL per point on the training data when it is known (the ring), else NaN. */
  readonly trueNll: number
  readonly checkpoints: RealNvpCheckpoint[]
}

const N = 1000
const BATCH = 128
const GRID = 48
const SAMPLES = 1000
const FOLLOWED = 500
const CHECKPOINTS = 30
const LOG_2PI = Math.log(2 * Math.PI)
const RING = { modes: 8, radius: 2, sd: 0.2 }

/** The dataset of a run, from omai's generators. */
function dataset(name: FlowData, seed: number) {
  const key = keyFromPath(seed, 'lab', 'realnvp', name)
  if (name === 'moons') return generate(moons, { knobs: { n: N, noise: 0.06, spacing: 'random' }, key }).data
  if (name === 'ring') return generate(gaussianRing, { knobs: { n: N, ...RING }, key }).data
  if (name === 'pinwheel') return generate(pinwheel, { knobs: { n: N }, key }).data
  return generate(spirals, { knobs: { n: N, arms: 2, noise: 0.03 }, key }).data
}

/** Trains the flow; yields the share done and returns the run. */
export function* realNvpRun(input: RealNvpInput): Generator<number, RealNvpRun> {
  const data = dataset(input.data, input.seed)
  if (data.kind !== 'classification') throw new Error('realNvpRun: expected labelled 2-d data')
  const x = data.x as Tensor
  const xs = toFlat(x)
  const labels = toFlat(data.y as Tensor)
  const extent = Math.max(...xs.map(Math.abs))
  const box = Math.ceil(extent * 1.2 * 2) / 2
  const gridX = Array.from({ length: GRID }, (_, i) => -box + ((i + 0.5) * 2 * box) / GRID)
  const grid = tensor(gridX.flatMap((gy) => gridX.map((gx) => [gx, gy])))
  const trueNll =
    input.data === 'ring'
      ? -toFlat(
          gaussianMixtureDensity({ layout: 'circle', count: RING.modes, radius: RING.radius, sigma: RING.sd }).logProb(
            x,
          ),
        ).reduce((a, b) => a + b, 0) / N
      : Number.NaN

  const key = (...path: (string | number)[]) => keyFromPath(input.seed, 'lab', 'realnvp', ...path)
  const couplings = Array.from(
    { length: input.layers },
    (_, k) =>
      new blocks.AffineCoupling(
        mlp([2, input.width, input.width, 4], { activation: () => new ReLU(), key: key('layer', k) }),
        2,
        { parity: k % 2 },
      ),
  )
  // Each conditioner's output layer starts at zero, so every coupling starts as the identity.
  const last = '2'
  const start: Params[] = couplings.map((c) => {
    const p = c.params
    const cond = p['conditioner'] as Params
    return { ...p, conditioner: { ...cond, [last]: treeMap(zerosLike, cond[last] as Params) } }
  })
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

  // An even stride through the data, so every mode is represented (generators list the data mode by mode).
  const followedIds = Array.from({ length: Math.min(FOLLOWED, N) }, (_, i) =>
    Math.floor((i * N) / Math.min(FOLLOWED, N)),
  )
  const followed = tensor(followedIds.map((i) => [xs[2 * i], xs[2 * i + 1]]))
  const base = normal(key('base'), [SAMPLES, 2])
  const optimizer = chain(clipByGlobalNorm(50), adam({ learningRate: input.rate }))
  let params = start
  let opt = optimizer.init(params)
  const nll = { step: [] as number[], value: [] as number[] }
  const checkpoints: RealNvpCheckpoint[] = []
  const record = (t: number) => {
    nll.step.push(t)
    nll.value.push(-average(toFlat(logDensity(params, followed))))
  }
  const checkpoint = (t: number) =>
    checkpoints.push({
      step: t,
      density: toFlat(logDensity(params, grid)).map(Math.exp),
      samples: toFlat(sample(params, base)),
      layers: forward(params, followed).outs.map((v) => toFlat(v)),
    })
  const every = Math.max(1, Math.round(input.steps / CHECKPOINTS))
  const recordEvery = Math.max(1, Math.floor(input.steps / 50))
  record(0)
  checkpoint(0)
  const loss = (p: Params[], batch: Value) => neg(mean(logDensity(p, batch)))
  for (let t = 1; t <= input.steps; t++) {
    const batch = take(x, randint(key('batch', t), [Math.min(BATCH, N)], 0, N), 0)
    const { value, grad } = valueAndGrad((p: Params[]) => loss(p, batch))(params)
    if (!Number.isFinite(toFlat(value)[0] ?? Number.NaN)) break
    const { updates, state } = optimizer.update(grad, opt, params)
    params = applyUpdates(params, updates) as Params[]
    opt = state
    if (t % recordEvery === 0 || t === input.steps) record(t)
    if (t % every === 0 || t === input.steps) checkpoint(t)
    if (t % 10 === 0) yield t / input.steps
  }
  return {
    steps: input.steps,
    box,
    gridX,
    layerLabels: followedIds.map((i) => labels[i] ?? 0),
    nll,
    trueNll,
    checkpoints,
  }
}

const average = (v: readonly number[]) => v.reduce((a, b) => a + b, 0) / Math.max(1, v.length)
