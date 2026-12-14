/**
 * The SVFM figure's training run, in the site's stage worker: a mixture of K deterministic vector fields (VF units) on
 * the 1-d failure cases of a neural ODE (Twomey, Kozłowski and Santos-Rodríguez, 2020, "Neural ODEs with stochastic
 * vector field mixtures", fig. 1), composed from omai-engine calls. Each component field is an MLP of (h, t) with one
 * hidden layer of 32 ReLU units; π(t₀) is a softmax of an affine map of (h(t₀), 0) (eq. 2). Under pick and stick π stays
 * at π(t₀); under forward filtering it is updated at each of the T = 5 grid times by learned emissions ψ and
 * transitions Ψ (eqs. 3 to 5), the component states moment-matched. The states are integrated by `odeSolver` (RK4, one
 * step per grid interval) with gradients through the steps, and the objective is the mixture density loss of the end
 * targets (eq. 10; the squared error for one component) plus 0.1 TLoss (eq. 8) or 0.1 VLoss (eq. 9) when chosen,
 * minimised by Adam (`adam` after `clipByGlobalNorm(1)`) on minibatches of 50. For the animation each point draws its
 * component from π(t₀) (seeded), and under forward filtering draws the next one at each grid time from the row of Ψ for
 * the component it is in, weighted by ψ; its path under that sequence of fields is solved by Dormand–Prince
 * (`solveIvp` RK45). Taking the most probable component instead sends every point of a split down one branch, since
 * the starts are nearly equal and so are their π(t₀).
 */
import { valueAndGrad } from 'omai-engine/autodiff'
import { odeSolver, solveIvp } from 'omai-engine/dynamics/ode'
import { mixtureDensityNll } from 'omai-engine/losses'
import { adam, applyUpdates, chain, clipByGlobalNorm } from 'omai-engine/optim'
import { foldIn, keyFromPath, normal, permutation, uniform, type Key } from 'omai-engine/random'
import {
  add,
  concat,
  div,
  exp,
  expandDims,
  eye,
  log,
  logSoftmax,
  logsumexp,
  matmul,
  maximum,
  mean,
  mul,
  ones,
  relu,
  reshape,
  sqrt,
  square,
  sub,
  sum,
  take,
  tensor,
  toArray,
  toFlat,
  transpose,
  zeros,
  type Value,
} from 'omai-engine/tensor'

export type SvfmTask = 'splitting' | 'crossing' | 'scaling'
export type ComponentSelection = 'pick-and-stick' | 'forward-filtering'

export interface SvfmInput {
  readonly task: SvfmTask
  /** 'svfm' for a mixture of `components` fields, 'node' for one field (a neural ODE). */
  readonly model: 'svfm' | 'node'
  readonly components: number
  readonly selection: ComponentSelection
  readonly transport: boolean
  readonly variance: boolean
  readonly steps: number
}

export interface SvfmResult {
  readonly input: SvfmInput
  /** Components K of the trained model. */
  readonly components: number
  /** The grid times t₀, …, t_T. */
  readonly gridTimes: number[]
  /** The frame times of the drawn paths, four per grid interval. */
  readonly frameTimes: number[]
  /** Mean paths of every point, [frames × P] (the state is 1-d). */
  readonly paths: number[]
  /** π along the mean paths at the grid times, [(T + 1) × P × K]. */
  readonly weights: number[]
  /** The end target of every point, [P]. */
  readonly targets: number[]
  /** The minibatch objective at each step. */
  readonly loss: number[]
}

const N = 60
const GRID = 5
const HIDDEN = 32
const BATCH = 50
const RATE = 0.01
const LAMBDA = 0.1
const FRAMES_PER_INTERVAL = 4
/** The prior's logits are scaled by this, so under Adam the components specialise before π(t₀) commits. */
const PRIOR_RATE = 0.2
const STICKINESS = 0.9

/**
 * A 1-d failure case of a neural ODE: starts x(0) and targets x(1). Crossing: x(0) ≈ ∓1 and x(1) = −x(0). Splitting:
 * x(0) ≈ 0 and x(1) ≈ ±1 with equal probability. Scaling: x(0) ≈ −1 and x(1) = x(0) + L with log L ~ N(log 2, 0.25²).
 * Jitter on the starts (and on the splitting targets) has standard deviation 0.05.
 */
export function odeFailureCase(key: Key, kind: SvfmTask, n: number): { x: number[]; y: number[] } {
  const u = toFlat(uniform(foldIn(key, 0), [n]))
  const e = toFlat(normal(foldIn(key, 1), [2 * n]))
  const x: number[] = []
  const y: number[] = []
  for (let i = 0; i < n; i++) {
    const branch = (u[i] ?? 0) < 0.5 ? -1 : 1
    const a = 0.05 * (e[2 * i] ?? 0)
    const b = e[2 * i + 1] ?? 0
    if (kind === 'crossing') {
      x.push(branch + a)
      y.push(-(branch + a))
    } else if (kind === 'splitting') {
      x.push(a)
      y.push(branch + 0.05 * b)
    } else {
      x.push(-1 + a)
      y.push(-1 + a + 2 * Math.exp(0.25 * b))
    }
  }
  return { x, y }
}

/** K stacked layers, `weight` [K, in, out] and `bias` [K, 1, out]. */
type Layer = { weight: Value; bias: Value }
type Params = {
  fields: Layer[]
  prior: Layer[]
  emission: Layer[]
  transition: Layer[]
  logNoise: Value
}

/** A stacked layer: weights uniform on ±bound (He for hidden layers, Xavier with a gain for output layers), zero biases. */
function layer(key: Key, K: number, inF: number, out: number, bound: number, bias?: number[]): Layer {
  return {
    weight: uniform(key, [K, inF, out], { low: -bound, high: bound }),
    bias: bias ? reshape(tensor(bias), [K, 1, out]) : zeros([K, 1, out]),
  }
}
const he = (inF: number) => Math.sqrt(6 / inF)
const xavier = (inF: number, out: number, gain: number) => gain * Math.sqrt(6 / (inF + out))

/** K MLPs at once by batched products: inputs [K, B, in] or [B, in], outputs [K, B, out]. */
function stacked(layers: readonly Layer[], x: Value): Value {
  let h = x
  layers.forEach((l, i) => {
    h = add(matmul(h, l.weight), l.bias)
    if (i < layers.length - 1) h = relu(h)
  })
  return h
}

/** The inputs of a network: the states and the time, joined on the last axis. */
const inputsOf = (z: Value, t: number): Value => concat([z, mul(ones([...z.shape.slice(0, -1), 1]), t)], -1)

/** The model's moments over the grid for a batch of starts x [B, 1]. */
interface Propagation {
  /** Component states after the update at each grid time, [K, B, 1]. */
  states: Value[]
  /** Component states where each interval ended, before the update, [K, B, 1]. */
  arrived: Value[]
  /** Spread of each component, [K, B]. */
  spread: Value[]
  /** log π, [B, K]. */
  logWeights: Value[]
  /** The mean field at the arrived states, [K, B, 1]. */
  fields: Value[]
}

function svfm(K: number, selection: ComponentSelection) {
  const S = 1
  const inF = S + 1
  const filtering = selection === 'forward-filtering' && K > 1
  const times = Array.from({ length: GRID + 1 }, (_, i) => i / GRID)
  const solve = odeSolver('RK4', { dt: 1 / GRID })
  const rho = STICKINESS
  const fixedEye = eye(K)

  const init = (key: Key): Params => {
    const stay = Math.log((rho * Math.max(1, K - 1)) / (1 - rho))
    return {
      fields: [
        layer(foldIn(key, 0), K, inF, HIDDEN, he(inF)),
        layer(foldIn(key, 1), K, HIDDEN, S, xavier(HIDDEN, S, 0.5)),
      ],
      prior: K === 1 ? [] : [layer(foldIn(key, 2), 1, inF, K, xavier(inF, K, 1))],
      emission: filtering ? [layer(foldIn(key, 3), 1, inF, K, xavier(inF, K, 0.1))] : [],
      transition: filtering
        ? [
            layer(
              foldIn(key, 4),
              1,
              inF,
              K * K,
              xavier(inF, K * K, 0.1),
              Array.from({ length: K * K }, (_, q) => (Math.floor(q / K) === q % K ? stay : 0)),
            ),
          ]
        : [],
      logNoise: tensor(Math.log(0.1)),
    }
  }

  const field = (p: Params, t: number, z: Value): Value => stacked(p.fields, inputsOf(z, t))

  const prior = (p: Params, h: Value): Value => {
    const B = h.shape[0] ?? 0
    if (K === 1) return zeros([B, 1])
    return logSoftmax(reshape(mul(stacked(p.prior, inputsOf(h, 0)), PRIOR_RATE), [B, K]), -1)
  }

  /** Forward filtering at a grid time (eq. 5): the new log π and the moment-matched states and spreads. */
  const filter = (p: Params, t: number, logW: Value, states: Value, spread: Value) => {
    if (!filtering) return { logW, states, spread }
    const B = states.shape[1] ?? 0
    const x = reshape(inputsOf(states, t), [K * B, inF])
    // log ψ_j at the state reached under component j: [K(j), B].
    const logPsi = sum(
      mul(reshape(logSoftmax(stacked(p.emission, x), -1), [K, B, K]), reshape(fixedEye, [K, 1, K])),
      -1,
    )
    // Row j of log Ψ at the state reached under j: [K(j), B, K(k)].
    const logRow = sum(
      mul(logSoftmax(reshape(stacked(p.transition, x), [K, B, K, K]), -1), reshape(fixedEye, [K, 1, K, 1])),
      2,
    )
    const logJoint = add(add(expandDims(transpose(logW, [1, 0]), -1), expandDims(logPsi, -1)), logRow)
    const logUnnorm = logsumexp(logJoint, 0) // [B, K]
    const next = sub(logUnnorm, expandDims(logsumexp(logUnnorm, -1), -1))
    // ω_jk = P(j at the last grid time | k now), [B, K(k), K(j)].
    const omega = exp(transpose(sub(logJoint, expandDims(logUnnorm, 0)), [1, 2, 0]))
    const m = transpose(states, [1, 0, 2]) // [B, K(j), S]
    const mixed = matmul(omega, m) // [B, K(k), S]
    const second = add(square(transpose(spread, [1, 0])), div(sum(square(m), -1), S)) // [B, K(j)]
    const mixedSecond = reshape(matmul(omega, expandDims(second, -1)), [B, K])
    const v = sub(mixedSecond, div(sum(square(mixed), -1), S))
    return {
      logW: next,
      states: transpose(mixed, [1, 0, 2]),
      spread: transpose(sqrt(add(maximum(v, 0), 1e-12)), [1, 0]),
    }
  }

  const propagate = (p: Params, x: Value): Propagation => {
    const B = x.shape[0] ?? 0
    const start = mul(expandDims(x, 0), ones([K, 1, 1]))
    let logW = prior(p, x)
    const out: Propagation = {
      states: [start],
      arrived: [start],
      spread: [zeros([K, B])],
      logWeights: [logW],
      fields: [field(p, 0, start)],
    }
    // VF units have no spread of their own: the spread only changes when forward filtering mixes the components.
    if (!filtering) {
      const ys = solve((t, z) => field(p, t, z), start, times)
      for (let i = 1; i < ys.length; i++) {
        const m = ys[i] ?? start
        out.states.push(m)
        out.arrived.push(m)
        out.spread.push(zeros([K, B]))
        out.logWeights.push(logW)
        out.fields.push(field(p, times[i] ?? 1, m))
      }
      return out
    }
    let m = start
    let r: Value = zeros([K, B])
    for (let i = 1; i < times.length; i++) {
      const ys = solve((t, z) => field(p, t, z), m, [times[i - 1] ?? 0, times[i] ?? 1])
      const arrived = ys[ys.length - 1] ?? m
      out.arrived.push(arrived)
      out.fields.push(field(p, times[i] ?? 1, arrived))
      const f = filter(p, times[i] ?? 1, logW, arrived, r)
      logW = f.logW
      m = f.states
      r = f.spread
      out.states.push(m)
      out.spread.push(r)
      out.logWeights.push(logW)
    }
    return out
  }

  /** TLoss (eq. 8): the π-weighted squared distance each component travels per interval. */
  const transportLoss = (q: Propagation): Value => {
    let total: Value = tensor(0)
    for (let i = 1; i <= GRID; i++) {
      const step = sum(square(sub(q.arrived[i] ?? 0, q.states[i - 1] ?? 0)), -1) // [K, B]
      total = add(total, mean(sum(mul(transpose(exp(q.logWeights[i - 1] ?? 0), [1, 0]), step), 0)))
    }
    return div(total, GRID)
  }

  /** VLoss (eq. 9): the π-weighted spread of each component's field about its mean along the path. */
  const varianceLoss = (q: Propagation): Value => {
    let avg: Value = tensor(0)
    for (let i = 1; i <= GRID; i++) avg = add(avg, div(q.fields[i] ?? 0, GRID))
    let total: Value = tensor(0)
    for (let i = 1; i <= GRID; i++) {
      const dev = sum(square(sub(q.fields[i] ?? 0, avg)), -1)
      total = add(total, mean(sum(mul(transpose(exp(q.logWeights[i] ?? 0), [1, 0]), dev), 0)))
    }
    return div(total, GRID)
  }

  /** The predictive loss at t_T: the squared error of one field, else the mixture density loss (eq. 10). */
  const predictive = (p: Params, q: Propagation, y: Value): Value => {
    const B = y.shape[0] ?? 0
    const m = reshape(transpose(q.states[GRID] ?? 0, [1, 0, 2]), [B, K]) // [B, K]
    if (K === 1) return mean(square(sub(reshape(m, [B]), y)))
    const sd = sqrt(add(square(transpose(q.spread[GRID] ?? 0, [1, 0])), exp(mul(p.logNoise, 2))))
    return mixtureDensityNll(q.logWeights[GRID] ?? 0, m, sd, y)
  }

  return { init, field, prior, filter, propagate, transportLoss, varianceLoss, predictive, times }
}

export function trainSvfm(input: SvfmInput, progress: (fraction: number) => void): SvfmResult {
  const K = input.model === 'svfm' ? input.components : 1
  const data = odeFailureCase(keyFromPath(0, 'svfm-demo', input.task), input.task, N)
  const model = svfm(K, input.selection)
  const root = keyFromPath(0, 'svfm-demo', input.task, input.model, K)
  let params = model.init(foldIn(root, 0))
  const X = reshape(tensor(data.x), [N, 1])
  const Y = tensor(data.y)
  const objective = (p: Params, x: Value, y: Value): Value => {
    const q = model.propagate(p, x)
    let total = model.predictive(p, q, y)
    if (input.transport) total = add(total, mul(model.transportLoss(q), LAMBDA))
    if (input.variance) total = add(total, mul(model.varianceLoss(q), LAMBDA))
    return total
  }
  const optimizer = chain(clipByGlobalNorm(1), adam({ learningRate: RATE }))
  let state = optimizer.init(params)
  const perEpoch = Math.ceil(N / BATCH)
  const loss: number[] = []
  let order: number[] = []
  for (let step = 0; step < input.steps; step++) {
    const within = step % perEpoch
    if (within === 0) order = toFlat(permutation(foldIn(root, 1000 + step / perEpoch), N))
    const rows = tensor(order.slice(within * BATCH, (within + 1) * BATCH), { dtype: 'int32' })
    const x = take(X, rows, 0)
    const y = take(Y, rows, 0)
    const { value, grad } = valueAndGrad((p: Params) => objective(p, x, y))(params)
    loss.push(toFlat(value)[0] ?? Number.NaN)
    const u = optimizer.update(grad, state, params)
    state = u.state
    params = applyUpdates(params, u.updates) as Params
    if (step % 5 === 0) progress((0.9 * (step + 1)) / input.steps)
  }

  // Sampled paths: each point draws its component from π(t₀), and under forward filtering redraws it at each grid time
  // from the filtered weights given the component it was in.
  const P = N
  const F = GRID * FRAMES_PER_INTERVAL
  const frameTimes = Array.from({ length: F + 1 }, (_, f) => f / F)
  const draws = toFlat(uniform(foldIn(root, 2), [GRID + 1, P]))
  const sampleRows = (w: number[], i: number) =>
    Array.from({ length: P }, (_, b) => {
      const u = draws[i * P + b] ?? 0
      let c = 0
      for (let k = 0; k < K; k++) {
        c += w[b * K + k] ?? 0
        if (u < c) return k
      }
      return K - 1
    })
  let h = [...data.x]
  let pi = Array.from(toFlat(exp(model.prior(params, reshape(tensor(h), [P, 1])))))
  const weights = [...pi]
  const paths = [...h]
  let comps = sampleRows(pi, 0)
  const filtering = input.selection === 'forward-filtering' && K > 1
  const oneHot = (ks: number[]) => tensor(ks.map((k) => Array.from({ length: K }, (_, j) => (j === k ? 1 : 0)))) // [P, K]
  // Forward filtering moves every component's state, as in training: [K, P, 1] after the update at each grid time.
  let states = mul(ones([K, 1, 1]), reshape(tensor(h), [1, P, 1]))
  let spread: Value = zeros([K, P])
  let logW = log(maximum(reshape(tensor(pi), [P, K]), 1e-300))
  for (let i = 0; i < GRID; i++) {
    const t0 = i / GRID
    const t1 = (i + 1) / GRID
    const ts = Array.from({ length: FRAMES_PER_INTERVAL + 1 }, (_, f) => t0 + (f * (t1 - t0)) / FRAMES_PER_INTERVAL)
    if (!filtering) {
      // Pick and stick: each point follows the field of the component it drew, from its own state.
      const chosen = oneHot(comps)
      const rhs = (t: number, z: Value): Value => {
        const all = model.field(params, t, mul(ones([K, 1, 1]), expandDims(reshape(z, [P, 1]), 0))) // [K, P, 1]
        return sum(mul(transpose(reshape(all, [K, P]), [1, 0]), chosen), -1)
      }
      const sol = solveIvp(rhs, [t0, t1], tensor(h), { method: 'RK45', rtol: 1e-4, atol: 1e-6, tEval: ts })
      const ys = toArray(sol.y) as number[][]
      for (let f = 1; f < ys.length; f++) paths.push(...(ys[f] ?? []))
      h = ys[ys.length - 1] ?? h
      weights.push(...pi)
      continue
    }
    // Forward filtering: every component's moment-matched state is carried along its own field over the interval, and
    // a point draws the path of the component it is in. At the grid time the filter mixes the states (eq. 5) and the
    // point draws its next component from its row of Ψ weighted by ψ.
    const rhs = (t: number, z: Value): Value => reshape(model.field(params, t, reshape(z, [K, P, 1])), [K * P])
    const sol = solveIvp(rhs, [t0, t1], reshape(states, [K * P]), { method: 'RK45', rtol: 1e-4, atol: 1e-6, tEval: ts })
    const ys = toArray(sol.y) as number[][] // [frames, K * P]
    for (let f = 1; f < ys.length; f++) paths.push(...comps.map((k, b) => ys[f]?.[k * P + b] ?? Number.NaN))
    const arrived = reshape(tensor(ys[ys.length - 1] ?? []), [K, P, 1])
    const marginal = model.filter(params, t1, logW, arrived, spread)
    const given = model.filter(params, t1, log(maximum(oneHot(comps), 1e-300)), arrived, spread)
    logW = marginal.logW
    states = marginal.states
    spread = marginal.spread
    pi = Array.from(toFlat(exp(logW)))
    weights.push(...pi)
    comps = sampleRows(Array.from(toFlat(exp(given.logW))), i + 1)
  }
  progress(1)
  return {
    input,
    components: K,
    gridTimes: model.times,
    frameTimes,
    paths,
    weights,
    targets: data.y,
    loss,
  }
}
