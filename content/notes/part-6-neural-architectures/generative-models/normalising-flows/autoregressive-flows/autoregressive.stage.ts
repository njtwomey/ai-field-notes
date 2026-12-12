/**
 * The autoregressive-flows figure's two training runs, in the site's stage worker. One flow of K masked autoregressive
 * layers (the engine's `bijectors.autoregressive` with a `madeConditioner`, the coordinates reversed between layers)
 * is fitted to samples of a 2-D target by maximum likelihood: that is MAF, whose density pass is the cheap one. The same
 * architecture read the other way round (`bijectors.inverseAutoregressive`) is fitted to the target's exact log
 * density by minimising the reverse KL divergence on its own samples: that is IAF, whose sampling pass is the cheap
 * one. Both runs return their density on a grid, samples and the loss over training.
 */
import { valueAndGrad } from 'omai-engine/autodiff'
import { bananaDensity, gaussianMixtureDensity, ringDensity, type Density } from 'omai-engine/datasets'
import { bijectors } from 'omai-engine/dists'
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
  toArray,
  toFlat,
  type Value,
} from 'omai-engine/tensor'

/** The 2-D targets. */
export type ArTarget = 'banana' | 'mixture' | 'rings'

/** What one run needs. */
export interface ArInput {
  readonly target: ArTarget
  readonly layers: number
  readonly steps: number
  readonly rate: number
  readonly seed: number
}

/** One fitted flow: its density on the grid, samples and loss curve. */
export interface ArFit {
  /** p(x) at each grid point, row i at gridY[i]. */
  readonly density: number[][]
  readonly samples: number[][]
  readonly loss: { readonly step: number[]; readonly value: number[] }
  /** The mean log density of held-out target samples under the flow (nats). */
  readonly heldOutLogLik: number
}

/** The two runs, the target's own density and the plotting window. */
export interface ArResult {
  readonly gridX: number[]
  readonly gridY: number[]
  readonly truth: number[][]
  readonly data: number[][]
  readonly maf: ArFit
  readonly iaf: ArFit
  /** The mean log density of the held-out samples under the target itself (the best possible value). */
  readonly truthLogLik: number
}

const N = 512
const HIDDEN = [16, 16]
const BATCH = 128
const GRID = 40
const SAMPLES = 400
const LOG_2PI = Math.log(2 * Math.PI)

/** The target density. */
export function arTarget(name: ArTarget): Density {
  if (name === 'banana') return bananaDensity({ a: 1.5, b: 0.4 })
  if (name === 'rings') return ringDensity({ radii: [1, 2.5] })
  return gaussianMixtureDensity({ radius: 2.5, sigma: 0.3 })
}

type MadeParams = { weights: Value[]; biases: Value[] }

/** log N(z; 0, I) per row of a [n, 2] batch. */
const baseLogProb = (z: Value): Value => sub(mul(sum(square(z), -1), -0.5), LOG_2PI)

/** The flow's layers for a parameter list: masked autoregressive layers with the coordinates reversed between them. */
function layersOf(ps: readonly MadeParams[], inverse: boolean): bijectors.Bijector[] {
  const out: bijectors.Bijector[] = []
  ps.forEach((p, k) => {
    const conditioner = bijectors.madeConditioner(p)
    out.push(inverse ? bijectors.inverseAutoregressive(conditioner) : bijectors.autoregressive(conditioner))
    if (k < ps.length - 1) out.push(bijectors.permute([1, 0]))
  })
  return out
}

/** Trains MAF and IAF on one target and returns both fits. */
export function trainAutoregressiveFlows(input: ArInput, progress: (fraction: number) => void): ArResult {
  const target = arTarget(input.target)
  const key = (...path: number[]) => keyFromPath(input.seed, 31, ...path)
  const x = target.sample(key(1), N).x
  const held = target.sample(key(2), N).x
  const data = toArray(x) as number[][]
  const [[x0, x1], [y0, y1]] = windowOf(data)
  const gridX = Array.from({ length: GRID }, (_, i) => x0 + ((i + 0.5) * (x1 - x0)) / GRID)
  const gridY = Array.from({ length: GRID }, (_, i) => y0 + ((i + 0.5) * (y1 - y0)) / GRID)
  const grid = tensor(gridY.flatMap((gy) => gridX.map((gx) => [gx, gy])))
  const toRows = (v: Value) => {
    const flat = toFlat(v)
    return gridY.map((_, i) => Array.from(flat.slice(i * GRID, (i + 1) * GRID)))
  }
  const start = Array.from(
    { length: input.layers },
    (_, k) => bijectors.madeParameters(2, HIDDEN, key(3, k)) as MadeParams,
  )

  // MAF: data -> base is the inverse of each layer, one conditioner pass each.
  const mafFlow = (ps: MadeParams[]) => bijectors.chain(layersOf(ps, false))
  const mafLogProb = (ps: MadeParams[], v: Value): Value => {
    const flow = mafFlow(ps)
    return add(baseLogProb(flow.inverse(v)), flow.inverseLogDetJacobian(v))
  }
  // IAF: base -> data is the forward map of each layer, one conditioner pass each.
  const iafFlow = (ps: MadeParams[]) => bijectors.chain(layersOf(ps, true))
  const iafSampleAndLogProb = (ps: MadeParams[], z: Value) => {
    const flow = iafFlow(ps)
    return { x: flow.forward(z), logq: sub(baseLogProb(z), flow.forwardLogDetJacobian(z)) }
  }

  const train = (objective: (ps: MadeParams[], t: number) => Value, offset: number) => {
    const optimizer = chain(clipByGlobalNorm(20), adam({ learningRate: input.rate }))
    let params = start
    let state = optimizer.init(params)
    const loss = { step: [] as number[], value: [] as number[] }
    const every = Math.max(1, Math.floor(input.steps / 50))
    for (let t = 1; t <= input.steps; t++) {
      const { value, grad } = valueAndGrad((p: unknown) => objective(p as MadeParams[], t))(params)
      const { updates, state: next } = optimizer.update(grad, state, params)
      params = applyUpdates(params, updates) as MadeParams[]
      state = next
      if (t % every === 0 || t === input.steps) {
        loss.step.push(t)
        loss.value.push(item(value as Value))
        progress((offset + t / input.steps) / 2)
      }
    }
    return { params, loss }
  }

  const maf = train((ps, t) => neg(mean(mafLogProb(ps, take(x, randint(key(4, t), [BATCH], 0, N), 0)))), 0)
  // Reverse KL: E_q[log q(x) - log p(x)] on the flow's own samples.
  const iaf = train((ps, t) => {
    const { x: xs, logq } = iafSampleAndLogProb(ps, normal(key(5, t), [BATCH, 2]))
    return mean(sub(logq, target.logProb(xs)))
  }, 1)

  const iafLogProb = (ps: MadeParams[], v: Value): Value => {
    const flow = iafFlow(ps)
    return add(baseLogProb(flow.inverse(v)), flow.inverseLogDetJacobian(v))
  }
  const fitOf = (logProb: (v: Value) => Value, samples: Value, loss: ArFit['loss']): ArFit => ({
    density: toRows(exp(logProb(grid))),
    samples: toArray(samples) as number[][],
    loss,
    heldOutLogLik: item(mean(logProb(held))),
  })
  const z = normal(foldIn(key(6), 0), [SAMPLES, 2])
  return {
    gridX,
    gridY,
    truth: toRows(exp(target.logProb(grid))),
    data,
    maf: fitOf((v) => mafLogProb(maf.params, v), mafFlow(maf.params).forward(z), maf.loss),
    iaf: fitOf((v) => iafLogProb(iaf.params, v), iafFlow(iaf.params).forward(z), iaf.loss),
    truthLogLik: item(mean(target.logProb(held))),
  }
}

/** A plotting window around the data, padded by a tenth on each side. */
function windowOf(data: readonly number[][]): [[number, number], [number, number]] {
  const span = (j: number): [number, number] => {
    const v = data.map((p) => p[j] ?? 0)
    const lo = Math.min(...v)
    const hi = Math.max(...v)
    const pad = 0.1 * (hi - lo)
    return [lo - pad, hi + pad]
  }
  return [span(0), span(1)]
}
