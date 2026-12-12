/**
 * A stochastic vector field mixture run (Twomey, Kozłowski & Santos-Rodríguez, 2020), composed on omai-engine for the
 * lab (TR-7 in OMAI_ENGINE_GAPS.md: omai has no SVFM). K component vector fields, VF units or SVF units (a direction
 * on the sphere and a log-normal length), are stacked MLPs; π(t) is chosen at t₀ (pick and stick) or forward-filtered on
 * a grid; the mean and spread of each component are carried through omai odeSolver; the paper's losses (MDLoss, TLoss,
 * VLoss, FLoss) are minimised by Adam. At checkpoints the realised paths of the shown points (one component draw and one
 * field sample per path, held for the solve) are solved by solveIvp (Dormand–Prince), one point at a time and all
 * together, with their evaluation counts. Also the NFE study of §4.3. Plain data in and out, for a worker.
 */
import { valueAndGrad } from 'omai-engine/autodiff'
import { odeSolver, solveIvp } from 'omai-engine/dynamics/ode'
import { mixtureDensityNll } from 'omai-engine/losses'
import { cubicSpline } from 'omai-engine/numerics/interpolate'
import { adam, applyUpdates, chain, clipByGlobalNorm } from 'omai-engine/optim'
import { foldIn, keyFromPath, normal, permutation, uniform, type Key } from 'omai-engine/random'
import {
  add,
  concat,
  div,
  exp,
  expandDims,
  eye,
  item,
  log,
  logSoftmax,
  logsumexp,
  matmul,
  maximum,
  mean,
  mul,
  neg,
  ones,
  relu,
  reshape,
  sigmoid,
  sliceAxis,
  softplus,
  sqrt,
  square,
  sub,
  sum,
  take,
  tanh,
  tensor,
  toFlat,
  transpose,
  treeFlatten,
  zeros,
  type Value,
} from 'omai-engine/tensor'
import { buildData, type DataSpec, type SvfmRunData } from './svfm-data'
import type {
  ComponentSelection,
  FieldActivation,
  SvfmArchitecture,
  SvfmCheckpoint,
  SvfmLossSettings,
  SvfmRun,
  SvfmRunOptions,
  SvfmTask,
} from './svfm-types'

/** The prior's logits are scaled by this, so under Adam the components specialise before π(t₀) commits. */
const PRIOR_RATE = 0.2

const now = () => performance.now()
const flat = (v: Value) => Float64Array.from(toFlat(v))
const asTensor = (a: ArrayLike<number>, shape: readonly number[]) => reshape(tensor(Array.from(a)), shape)
const spaced = (a: number, b: number, m: number): number[] =>
  Array.from({ length: m }, (_, i) => (m === 1 ? a : a + ((b - a) * i) / (m - 1)))
const describe = (e: unknown) => (e instanceof Error ? e.message : String(e))

// ── The model ───────────────────────────────────────────────────────────────────────────────────────────────────────

/** K stacked layers: weight [K, in, out] and bias [K, 1, out] (K = 1 for a shared trunk or a π network). */
type Layer = { weight: Value; bias: Value }
type Params = {
  fields: Layer[]
  prior: Layer[]
  emission: Layer[]
  transition: Layer[]
  /** The classifier readout [S, classes] (empty without classes). */
  readout: Layer[]
  logNoise: Value
}

/** The moments over the grid for a batch of starts. */
type Propagation = {
  /** Component means after the update at each grid time, [K, B, S]. */
  states: Value[]
  /** Component means where each interval ended, before the update, [K, B, S]. */
  arrived: Value[]
  /** Spread of each component, [K, B]. */
  spread: Value[]
  /** log π, [B, K]. */
  logWeights: Value[]
  /** The mean field at the arrived states, [K, B, S]. */
  fields: Value[]
}

type ModelOptions = Required<SvfmArchitecture> & {
  dim: number
  components: number
  stochastic: boolean
  selection: ComponentSelection
  augment: number
  context: number
  hidden: number
  layers: number
  activation: FieldActivation
  classes: number
  grid: number
  stepSize: number
  rtol: number
  atol: number
}

const activate = (a: FieldActivation, x: Value): Value =>
  a === 'relu' ? relu(x) : a === 'tanh' ? tanh(x) : softplus(x)

/** K MLPs at once by batched products: inputs [K, B, in] or [B, in], outputs [K, B, out]. */
function stacked(layers: readonly Layer[], x: Value, a: FieldActivation): Value {
  let h = x
  layers.forEach((l, i) => {
    h = add(matmul(h, l.weight), l.bias)
    if (i < layers.length - 1) h = activate(a, h)
  })
  return h
}

const widths = (inF: number, hidden: number, layers: number, out: number) => [
  inF,
  ...Array.from({ length: layers }, () => hidden),
  out,
]

/**
 * Stacked layers: weights uniform on ±bound (He for hidden layers, Xavier with a gain for the output layer; zero for gain
 * 0), zero biases except the output layer's when lastBias is given.
 */
function stackInit(
  key: Key,
  K: number,
  sizes: readonly number[],
  outGain = 1,
  sharedTrunk = false,
  lastBias?: (j: number) => number,
): Layer[] {
  return sizes.slice(0, -1).map((inF, l) => {
    const out = sizes[l + 1]
    const last = l === sizes.length - 2
    const bound = last ? outGain * Math.sqrt(6 / (inF + out)) : Math.sqrt(6 / inF)
    const k = sharedTrunk && !last ? 1 : K
    return {
      weight: bound > 0 ? uniform(foldIn(key, l), [k, inF, out], { low: -bound, high: bound }) : zeros([k, inF, out]),
      bias:
        last && lastBias
          ? asTensor(
              Array.from({ length: k * out }, (_, q) => lastBias(q % out)),
              [k, 1, out],
            )
          : zeros([k, 1, out]),
    }
  })
}

/** The model of fig. 6's lattice with its π networks (eqs. 2–5), moment propagation and readouts. */
function svfm(options: Partial<ModelOptions> & { dim: number }) {
  const o: ModelOptions = {
    components: 1,
    stochastic: false,
    selection: 'pick-and-stick',
    augment: 0,
    context: 0,
    hidden: 32,
    layers: 1,
    activation: 'relu',
    classes: 0,
    grid: 5,
    method: 'rk4',
    stepSize: 0.2,
    rtol: 1e-3,
    atol: 1e-5,
    maxVariance: 0.5,
    varianceBias: -5,
    learnVariance: true,
    sharedTrunk: false,
    timeDependent: true,
    prior: 'state',
    piHidden: 8,
    piLayers: 0,
    piActivation: options.activation ?? 'relu',
    temperature: 1,
    emissions: 'learned',
    transitions: 'learned',
    stickiness: 0.9,
    ...options,
  }
  const { dim: D, components: K, stochastic, augment, context: C } = o
  if (!(Number.isInteger(K) && K >= 1)) throw new Error('svfm: components must be a positive integer')
  if (!(Number.isInteger(o.grid) && o.grid >= 1)) throw new Error('svfm: grid must be a positive integer')
  const S = D + augment
  const inF = S + 1 + C
  const filtering = o.selection === 'forward-filtering' && K > 1
  const times = Array.from({ length: o.grid + 1 }, (_, i) => i / o.grid)
  const fieldOut = stochastic ? S + 2 : S
  const solve: (f: (t: number, y: Value) => Value, y0: Value, times: readonly number[]) => Value[] =
    o.method === 'dormand-prince'
      ? odeSolver('RK45', { rtol: o.rtol, atol: o.atol })
      : odeSolver(o.method === 'euler' ? 'Euler' : 'RK4', { dt: o.stepSize })
  const tt = (t: number) => (o.timeDependent ? t : 0)
  const fixedTau = o.maxVariance / (1 + Math.exp(-o.varianceBias))
  const rho = Math.min(1 - 1e-9, Math.max(1e-9, o.stickiness))
  const eyeK = eye(K)
  const fixedLogTransitions = asTensor(
    Array.from({ length: K * K }, (_, q) =>
      Math.log(Math.floor(q / K) === q % K ? rho : (1 - rho) / Math.max(1, K - 1)),
    ),
    [K, 1, K],
  )

  const lift = (x: Value): Value => (augment === 0 ? x : concat([x, zeros([x.shape[0], augment])], 1))

  /** The network inputs: the states, the time and the context, joined on the last axis. */
  const inputsOf = (z: Value, t: number, c: Value | null): Value => {
    const lead = z.shape.slice(0, -1)
    const parts: Value[] = [z, mul(ones([...lead, 1]), t)]
    if (c !== null) parts.push(lead.length === 2 ? mul(expandDims(c, 0), ones([lead[0], 1, C])) : c)
    return concat(parts, -1)
  }

  /** Each component's mean field and spread at states z [K, B, S] (eqs. 6–7 for SVF units). */
  const moments = (p: Params, t: number, z: Value, c: Value | null): { mean: Value; sd: Value } => {
    const raw = stacked(p.fields, inputsOf(z, tt(t), c), o.activation)
    const [k, b] = z.shape
    if (!stochastic) return { mean: raw, sd: zeros([k, b]) }
    const a = sliceAxis(raw, -1, 0, S)
    const length2 = sum(square(a), -1)
    if (!o.learnVariance) {
      const ev = Math.exp(fixedTau)
      const trace = mul(length2, ev * (ev - 1 + (S - 1) * fixedTau))
      return { mean: mul(a, Math.exp(0.5 * fixedTau)), sd: sqrt(add(div(trace, S), 1e-10)) }
    }
    const head = (j: number) => reshape(sliceAxis(raw, -1, S + j, S + j + 1), [k, b])
    const tauU = mul(sigmoid(head(0)), o.maxVariance)
    const tauV = mul(sigmoid(head(1)), o.maxVariance)
    const trace = mul(mul(length2, exp(tauV)), add(sub(exp(tauV), 1), mul(tauU, S - 1)))
    return { mean: mul(a, expandDims(exp(mul(tauV, 0.5)), -1)), sd: sqrt(add(div(trace, S), 1e-10)) }
  }

  /** log π(t₀) [B, K] at starts h [B, S] (eq. 2). */
  const prior = (p: Params, h: Value, c: Value | null): Value => {
    const B = h.shape[0]
    if (K === 1) return zeros([B, 1])
    const input = o.prior === 'constant' ? zeros([B, 1]) : inputsOf(h, 0, c)
    const logits = mul(stacked(p.prior, input, o.piActivation), PRIOR_RATE / o.temperature)
    return logSoftmax(reshape(logits, [B, K]), -1)
  }

  /** Forward filtering at a grid time (eq. 5): the new log π and the moment-matched states and spreads. */
  const filter = (p: Params, t: number, logW: Value, states: Value, spread: Value, c: Value | null) => {
    if (!filtering) return { logW, states, spread }
    const B = states.shape[1]
    const x = reshape(inputsOf(states, t, c), [K * B, inF])
    // log ψ_j at the state reached under component j: [K(j), B].
    const logPsi =
      o.emissions === 'uniform'
        ? zeros([K, B])
        : sum(
            mul(reshape(logSoftmax(stacked(p.emission, x, o.piActivation), -1), [K, B, K]), reshape(eyeK, [K, 1, K])),
            -1,
          )
    // Row j of log Ψ at the state reached under j: [K(j), B, K(k)].
    const logRow =
      o.transitions === 'fixed'
        ? fixedLogTransitions
        : sum(
            mul(
              logSoftmax(reshape(stacked(p.transition, x, o.piActivation), [K, B, K, K]), -1),
              reshape(eyeK, [K, 1, K, 1]),
            ),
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
    const variance = sub(mixedSecond, div(sum(square(mixed), -1), S))
    return {
      logW: next,
      states: transpose(mixed, [1, 0, 2]),
      spread: transpose(sqrt(add(maximum(variance, 0), 1e-12)), [1, 0]),
    }
  }

  /** The moments of every component over the grid for starts x [B, D]. */
  const propagate = (p: Params, x: Value, c: Value | null): Propagation => {
    const h0 = lift(x)
    const B = h0.shape[0]
    const start = mul(expandDims(h0, 0), ones([K, 1, 1]))
    // SVF units integrate their spread beside the mean (the last coordinate); VF units have none.
    const pack = (m: Value, r: Value) => (stochastic ? concat([m, expandDims(r, -1)], -1) : m)
    const split = (y: Value) =>
      stochastic
        ? { m: sliceAxis(y, -1, 0, S), r: reshape(sliceAxis(y, -1, S, S + 1), [K, B]) }
        : { m: y, r: zeros([K, B]) }
    const rhs = (t: number, y: Value): Value => {
      const { mean: f, sd } = moments(p, t, stochastic ? sliceAxis(y, -1, 0, S) : y, c)
      return stochastic ? concat([f, expandDims(sd, -1)], -1) : f
    }
    let logW = prior(p, h0, c)
    const out: Propagation = {
      states: [start],
      arrived: [start],
      spread: [zeros([K, B])],
      logWeights: [logW],
      fields: [moments(p, 0, start, c).mean],
    }
    if (!filtering) {
      const ys = solve(rhs, pack(start, zeros([K, B])), times)
      for (let i = 1; i < ys.length; i++) {
        const { m, r } = split(ys[i])
        out.states.push(m)
        out.arrived.push(m)
        out.spread.push(r)
        out.logWeights.push(logW)
        out.fields.push(moments(p, times[i], m, c).mean)
      }
      return out
    }
    let y = pack(start, zeros([K, B]))
    for (let i = 1; i < times.length; i++) {
      const ys = solve(rhs, y, [times[i - 1], times[i]])
      const { m, r } = split(ys[ys.length - 1])
      out.arrived.push(m)
      out.fields.push(moments(p, times[i], m, c).mean)
      const f = filter(p, times[i], logW, m, r, c)
      logW = f.logW
      out.states.push(f.states)
      out.spread.push(f.spread)
      out.logWeights.push(logW)
      y = pack(f.states, f.spread)
    }
    return out
  }

  /** The predictive mixture at grid time i: log π [B, K], means [B, K, D] and log scales [B, K, D]. */
  const output = (p: Params, q: Propagation, i: number) => {
    const m = sliceAxis(q.states[i], -1, 0, D) // [K, B, D]
    const B = m.shape[1]
    const sd2 = add(square(q.spread[i]), exp(mul(p.logNoise, 2))) // [K, B]
    const logScale = mul(log(sd2), 0.5)
    return {
      logWeights: q.logWeights[i],
      means: transpose(m, [1, 0, 2]),
      logScales: mul(expandDims(transpose(logScale, [1, 0]), -1), ones([B, K, D])),
    }
  }

  /** log p(class | component) [B, K, classes] at the end, a probit-style shrink for SVF spreads. */
  const classLogLikelihoods = (p: Params, q: Propagation): Value => {
    const r = p.readout[0]
    if (!r) throw new Error('svfm: no classifier readout (classes = 0)')
    const last = q.states.length - 1
    const m = transpose(q.states[last], [1, 0, 2]) // [B, K, S]
    let logits = add(matmul(m, r.weight), r.bias)
    if (stochastic) {
      const r2 = expandDims(square(transpose(q.spread[last], [1, 0])), -1) // [B, K, 1]
      const w2 = sum(square(r.weight), 0) // [classes]
      logits = div(logits, sqrt(add(mul(mul(r2, w2), Math.PI / 8), 1)))
    }
    return logSoftmax(logits, -1)
  }

  const init = (key: Key): Params => {
    const stay = Math.log((rho * Math.max(1, K - 1)) / (1 - rho))
    const piSizes = (out: number) => widths(inF, o.piHidden, o.piLayers, out)
    const xb = Math.sqrt(6 / (S + Math.max(1, o.classes)))
    return {
      fields: stackInit(
        foldIn(key, 0),
        K,
        widths(inF, o.hidden, o.layers, fieldOut),
        0.5,
        o.sharedTrunk,
        stochastic ? (j) => (j >= S ? o.varianceBias : 0) : undefined,
      ),
      prior:
        K === 1
          ? []
          : o.prior === 'constant'
            ? stackInit(foldIn(key, 1), 1, [1, K], 0)
            : stackInit(foldIn(key, 1), 1, piSizes(K)),
      emission: filtering && o.emissions === 'learned' ? stackInit(foldIn(key, 2), 1, piSizes(K), 0.1) : [],
      transition:
        filtering && o.transitions === 'learned'
          ? stackInit(foldIn(key, 3), 1, piSizes(K * K), 0.1, false, (j) => (Math.floor(j / K) === j % K ? stay : 0))
          : [],
      readout:
        o.classes > 0
          ? [{ weight: uniform(foldIn(key, 4), [S, o.classes], { low: -xb, high: xb }), bias: zeros([o.classes]) }]
          : [],
      logNoise: tensor(Math.log(0.1)),
    }
  }

  return { o, S, inF, times, init, lift, moments, prior, filter, propagate, output, classLogLikelihoods }
}

type Model = ReturnType<typeof svfm>

// ── Losses (§2.3) ───────────────────────────────────────────────────────────────────────────────────────────────────

const weightsAt = (q: Propagation, i: number): Value => transpose(exp(q.logWeights[i]), [1, 0])

/** TLoss (eq. 8): the π-weighted squared distance each component travels per interval. */
function transportLoss(q: Propagation): Value {
  const T = q.states.length - 1
  let total: Value = tensor(0)
  for (let i = 1; i <= T; i++) {
    const step = sum(square(sub(q.arrived[i], q.states[i - 1])), -1) // [K, B]
    total = add(total, mean(sum(mul(weightsAt(q, i - 1), step), 0)))
  }
  return div(total, T)
}

/** VLoss (eq. 9): the π-weighted spread of each component's field about its mean along the path. */
function varianceLoss(q: Propagation): Value {
  const T = q.states.length - 1
  let avg: Value = tensor(0)
  for (let i = 1; i <= T; i++) avg = add(avg, div(q.fields[i], T))
  let total: Value = tensor(0)
  for (let i = 1; i <= T; i++) {
    const dev = sum(square(sub(q.fields[i], avg)), -1) // [K, B]
    total = add(total, mean(sum(mul(weightsAt(q, i), dev), 0)))
  }
  return div(total, T)
}

/** A minibatch: starts, context, one-hot labels, end targets or the path at the grid times. */
type Batch = { x: Value; c: Value | null; onehot: Value | null; targets: Value | null; path: Value | null }

/** The objective of a run's losses: the predictive loss plus λ times TLoss and VLoss, or FLoss over the grid. */
function objective(m: Model, losses: SvfmLossSettings) {
  const { transport = false, variance = false, forecast = false, lambda = 0.1 } = losses
  const wT = losses.transportWeight ?? lambda
  const wV = losses.varianceWeight ?? lambda
  const K = m.o.components
  const D = m.o.dim
  const T = m.o.grid
  const single = K === 1 && !m.o.stochastic
  const predictive = losses.predictive ?? 'auto'
  const squared = predictive === 'squared-error' || (predictive === 'auto' && single)
  if (squared && K > 1) throw new Error('svfm: the squared error needs a single component (K = 1)')
  /** The squared error of the one VF, or the mixture density loss (eq. 10), at grid time i. */
  const ell = (p: Params, q: Propagation, i: number, y: Value): Value => {
    const B = y.shape[0]
    if (squared) {
      const mi = reshape(sliceAxis(sliceAxis(q.states[i], 0, 0, 1), -1, 0, D), [B, D])
      return mean(div(sum(square(sub(mi, y)), -1), D))
    }
    const out = m.output(p, q, i)
    return mixtureDensityNll(out.logWeights, out.means, exp(out.logScales), y)
  }
  return (p: Params, b: Batch) => {
    const q = m.propagate(p, b.x, b.c)
    const B = b.x.shape[0]
    let pred: Value
    if (b.onehot) {
      const picked = sum(mul(m.classLogLikelihoods(p, q), reshape(b.onehot, [B, 1, m.o.classes])), -1) // [B, K]
      pred = neg(mean(logsumexp(add(q.logWeights[T], picked), -1)))
    } else if (forecast) {
      if (!b.path) throw new Error('svfm: FLoss needs path targets')
      pred = tensor(0)
      for (let i = 1; i <= T; i++)
        pred = add(pred, div(ell(p, q, i, reshape(sliceAxis(b.path, 1, i, i + 1), [B, D])), T))
    } else {
      const y = b.targets ?? (b.path ? reshape(sliceAxis(b.path, 1, T, T + 1), [B, D]) : null)
      if (!y) throw new Error('svfm: no targets')
      pred = ell(p, q, T, y)
    }
    let total = pred
    if (transport) total = add(total, mul(transportLoss(q), wT))
    if (variance) total = add(total, mul(varianceLoss(q), wV))
    return { total, predictive: pred, q }
  }
}

/** Each walk's path interpolated at the grid times by a cubic spline (omai cubicSpline), [n × G × D]. */
function interpolatePaths(
  paths: Float64Array,
  times: readonly number[],
  n: number,
  D: number,
  grid: readonly number[],
) {
  const M = times.length
  const out = new Float64Array(n * grid.length * D)
  for (let i = 0; i < n; i++) {
    const spline = cubicSpline(Array.from(times), asTensor(paths.subarray(i * M * D, (i + 1) * M * D), [M, D]))
    out.set(flat(spline.evaluate(Array.from(grid))), i * grid.length * D)
  }
  return out
}

/** Adam with the gradient's global norm clipped. */
function trainer<P>(rate: number, clipNorm: number, start: P) {
  const optimizer = chain(clipByGlobalNorm(clipNorm), adam({ learningRate: rate }))
  let params = start
  let state = optimizer.init(start)
  return {
    get params() {
      return params
    },
    /** One update on loss; returns the loss before it, or NaN (and no update) when it is not finite. */
    step(loss: (p: P) => Value): number {
      const { value, grad } = valueAndGrad(loss)(params)
      const v = item(value)
      if (!Number.isFinite(v)) return Number.NaN
      const u = optimizer.update(grad, state, params)
      params = applyUpdates(params, u.updates) as P
      state = u.state
      return v
    },
  }
}

// ── Realised paths (§3): one component draw and one field sample per path, held for the solve ───────────────────────

type Mode = 'sample' | 'mean'
/** u picks each path's component; eps [P × (S + 1)] samples its SVF (the direction, then the length). */
type Realisation = { u: Float64Array; eps: Float64Array }

const realisation = (key: Key, P: number, S: number): Realisation => ({
  u: flat(uniform(foldIn(key, 0), [P])),
  eps: flat(normal(foldIn(key, 1), [P * (S + 1)])),
})

/** A component from π: drawn with the path's uniform, or the most probable ('mean'). */
function pickComponent(pi: ArrayLike<number>, at: number, K: number, u: number, mode: Mode): number {
  if (mode === 'mean') {
    let best = 0
    for (let k = 1; k < K; k++) if (pi[at + k] > pi[at + best]) best = k
    return best
  }
  let acc = 0
  for (let k = 0; k < K; k++) {
    acc += pi[at + k]
    if (u < acc) return k
  }
  return K - 1
}

/** The realised field of each path: its component's VF, or that SVF's sample with the path's fixed draws. */
function realiser(m: Model, p: Params, real: Realisation, mode: Mode, ctx: Float64Array | null) {
  const { S, inF, o } = m
  const K = o.components
  const C = o.context
  const out = o.stochastic ? S + 2 : S
  const sig = (v: number) => 1 / (1 + Math.exp(-v))
  const transform = (raw: Float64Array, base: number, r: number, f: Float64Array, fo: number) => {
    if (!o.stochastic) {
      for (let j = 0; j < S; j++) f[fo + j] = raw[base + j]
      return
    }
    let n2 = 0
    for (let j = 0; j < S; j++) n2 += raw[base + j] ** 2
    const tauU = o.maxVariance * sig(o.learnVariance ? raw[base + S] : o.varianceBias)
    const tauV = o.maxVariance * sig(o.learnVariance ? raw[base + S + 1] : o.varianceBias)
    if (mode === 'mean' || n2 === 0) {
      for (let j = 0; j < S; j++) f[fo + j] = raw[base + j] * Math.exp(0.5 * tauV)
      return
    }
    // A direction about the mean direction μ on the sphere (spread τ_U), and a log-normal length (spread τ_V).
    const nrm = Math.sqrt(n2)
    const e0 = r * (S + 1)
    let dot = 0
    for (let j = 0; j < S; j++) dot += (real.eps[e0 + j] * raw[base + j]) / nrm
    const u = new Float64Array(S)
    let un = 0
    for (let j = 0; j < S; j++) {
      const mu = raw[base + j] / nrm
      u[j] = mu + Math.sqrt(tauU) * (real.eps[e0 + j] - dot * mu)
      un += u[j] ** 2
    }
    const L = nrm * Math.exp(Math.sqrt(tauV) * real.eps[e0 + S])
    for (let j = 0; j < S; j++) f[fo + j] = (L * u[j]) / Math.sqrt(un)
  }
  const inputs = (rows: number, row: (a: number) => number, t: number, h: ArrayLike<number>) => {
    const x = new Array<number>(rows * inF)
    for (let a = 0; a < rows; a++) {
      const r = row(a)
      for (let j = 0; j < S; j++) x[a * inF + j] = h[a * S + j]
      x[a * inF + S] = o.timeDependent ? t : 0
      for (let j = 0; j < C; j++) x[a * inF + S + 1 + j] = ctx ? ctx[r * C + j] : 0
    }
    return x
  }
  const ofComponent = Array.from({ length: K }, (_, k) =>
    p.fields.map((l) =>
      l.weight.shape[0] === 1 ? l : { weight: sliceAxis(l.weight, 0, k, k + 1), bias: sliceAxis(l.bias, 0, k, k + 1) },
    ),
  )
  return {
    /** Path r alone under component k at state h [S]. */
    one(k: number, r: number, t: number, h: ArrayLike<number>): Float64Array {
      const raw = flat(
        stacked(
          ofComponent[k],
          asTensor(
            inputs(1, () => r, t, h),
            [1, 1, inF],
          ),
          o.activation,
        ),
      )
      const f = new Float64Array(S)
      transform(raw, 0, r, f, 0)
      return f
    },
    /** Every path at once (states [P × S]), each under its component. */
    all(comps: Int32Array, t: number, h: ArrayLike<number>): Float64Array {
      const P = comps.length
      const x = mul(
        ones([K, 1, 1]),
        asTensor(
          inputs(P, (a) => a, t, h),
          [1, P, inF],
        ),
      )
      const raw = flat(stacked(p.fields, x, o.activation)) // [K, P, out]
      const f = new Float64Array(P * S)
      for (let r = 0; r < P; r++) transform(raw, (comps[r] * P + r) * out, r, f, r * S)
      return f
    },
  }
}

type RealisedOptions = {
  rtol: number
  atol: number
  /** Stored frames per grid interval (0: none). */
  frames: number
  /** Also solve every path together as one system. */
  batch: boolean
  /** Also the variance of each path's field over the grid times. */
  variance: boolean
}

/**
 * The realised paths of starts x0 [P × D]: each solved alone by Dormand–Prince (solveIvp) through the grid, the
 * component re-drawn after forward filtering at each grid time, with its evaluation count; optionally all of them as
 * one system (one step size for every path, the error over every coordinate).
 */
function realisedPaths(
  m: Model,
  p: Params,
  x0: Float64Array,
  ctx: Float64Array | null,
  real: Realisation,
  mode: Mode,
  opt: RealisedOptions,
) {
  const { S, o } = m
  const K = o.components
  const T = o.grid
  const D = o.dim
  const P = x0.length / D
  const h0 = flat(m.lift(asTensor(x0, [P, D])))
  const filtering = o.selection === 'forward-filtering' && K > 1
  const field = realiser(m, p, real, mode, ctx)
  const ctxT = ctx ? asTensor(ctx, [P, o.context]) : null
  const prior0 = flat(exp(m.prior(p, asTensor(h0, [P, S]), ctxT)))
  const filterOn = (t: number, pi: Float64Array, h: Float64Array) =>
    flat(
      exp(
        m.filter(
          p,
          t,
          log(maximum(asTensor(pi, [P, K]), 1e-300)),
          mul(ones([K, 1, 1]), asTensor(h, [1, P, S])),
          zeros([K, P]),
          ctxT,
        ).logW,
      ),
    )
  const picks = (pi: Float64Array) =>
    Int32Array.from({ length: P }, (_, r) => pickComponent(pi, r * K, K, real.u[r], mode))
  // Pick and stick solves [0, 1] at once; forward filtering stops at every grid time to re-draw the component.
  const cuts = filtering ? Array.from({ length: T + 1 }, (_, i) => i) : [0, T]
  const fpi = Math.max(0, opt.frames)
  const F = T * fpi
  const paths = new Float64Array(fpi > 0 ? (F + 1) * P * S : 0)
  const atGrid = new Float64Array((T + 1) * P * S)
  const weights = new Float64Array((T + 1) * P * K)
  const components = new Int32Array(T * P)
  const nfe = new Int32Array(P)
  const h = Float64Array.from(h0)
  let pi = prior0
  if (fpi > 0) paths.set(h, 0)
  atGrid.set(h, 0)
  weights.set(pi, 0)
  const comps = picks(pi)
  for (let c = 0; c + 1 < cuts.length; c++) {
    const [g0, g1] = [cuts[c], cuts[c + 1]]
    // Stops: the frames (or the grid times) in [g0, g1], with where each is stored.
    const stops: { t: number; frame: number; grid: number }[] = []
    if (fpi > 0)
      for (let f = g0 * fpi; f <= g1 * fpi; f++) stops.push({ t: f / F, frame: f, grid: f % fpi === 0 ? f / fpi : -1 })
    else for (let g = g0; g <= g1; g++) stops.push({ t: g / T, frame: -1, grid: g })
    const tEval = stops.map((s) => s.t)
    for (let r = 0; r < P; r++) {
      const k = comps[r]
      const sol = solveIvp(
        (t, y) => tensor(Array.from(field.one(k, r, t, flat(y)))),
        [g0 / T, g1 / T],
        tensor(Array.from(h.subarray(r * S, r * S + S))),
        { rtol: opt.rtol, atol: opt.atol, tEval, maxSteps: 2000 },
      )
      nfe[r] += sol.nfev
      const ys = flat(sol.y)
      stops.forEach((s, q) => {
        for (let j = 0; j < S; j++) {
          const v = ys[q * S + j]
          if (s.frame >= 0) paths[(s.frame * P + r) * S + j] = v
          if (s.grid >= 0) atGrid[(s.grid * P + r) * S + j] = v
        }
      })
      for (let j = 0; j < S; j++) h[r * S + j] = ys[(stops.length - 1) * S + j]
    }
    for (let g = g0; g < g1; g++) components.set(comps, g * P)
    if (filtering) {
      pi = filterOn(g1 / T, pi, h)
      comps.set(picks(pi))
    }
    for (let g = g0 + 1; g <= g1; g++) weights.set(pi, g * P * K)
  }
  let batchNfe = 0
  if (opt.batch) {
    const hb = Float64Array.from(h0)
    let pib = prior0
    const cb = picks(pib)
    for (let c = 0; c + 1 < cuts.length; c++) {
      const [g0, g1] = [cuts[c], cuts[c + 1]]
      const sol = solveIvp(
        (t, y) => tensor(Array.from(field.all(cb, t, flat(y)))),
        [g0 / T, g1 / T],
        tensor(Array.from(hb)),
        { rtol: opt.rtol, atol: opt.atol, tEval: [g1 / T], maxSteps: 2000 },
      )
      batchNfe += sol.nfev
      hb.set(flat(sol.y).subarray(0, P * S))
      if (filtering && c + 2 < cuts.length) {
        pib = filterOn(g1 / T, pib, hb)
        cb.set(picks(pib))
      }
    }
  }
  let fieldVariance = new Float64Array(0)
  if (opt.variance) {
    const fields: Float64Array[] = []
    for (let i = 1; i <= T; i++)
      fields.push(field.all(components.slice((i - 1) * P, i * P), i / T, atGrid.subarray(i * P * S, (i + 1) * P * S)))
    fieldVariance = new Float64Array(P)
    for (let r = 0; r < P; r++)
      for (let j = 0; j < S; j++) {
        let avg = 0
        for (const f of fields) avg += f[r * S + j] / T
        for (const f of fields) fieldVariance[r] += (f[r * S + j] - avg) ** 2 / T
      }
  }
  return { paths, weights, components, nfe, batchNfe, fieldVariance }
}

// ── A run ───────────────────────────────────────────────────────────────────────────────────────────────────────────

/** A finished run with its model and last parameters (null when it failed before training). */
export type Trained = { run: SvfmRun; model: Model; params: Params | null }

/**
 * Train an SVFM-family model on the data, yielding the share done within [from, to]: minibatch Adam on the objective,
 * with a checkpoint at the start and every steps/checkpoints iterations.
 */
export function* svfmTrain(
  data: SvfmRunData,
  options: SvfmRunOptions = {},
  from = 0,
  to = 1,
): Generator<number, Trained> {
  const task: SvfmTask = options.task ?? (data.paths ? 'forecast' : data.labels ? 'classification' : 'endpoint')
  const {
    components = 1,
    stochastic = false,
    selection = 'pick-and-stick',
    augment = 0,
    maxVariance = 0.5,
    hidden = 32,
    layers = 1,
    activation = 'relu',
    grid = 5,
    stepSize = 1 / grid,
    losses = {},
    steps = 300,
    batchSize = 50,
    learningRate = 0.01,
    clipNorm = 1,
    seed = 0,
    shown: shownCount = 160,
    framesPerInterval = 4,
    fieldGrid = 13,
    decisionGrid = 32,
    rtol = 1e-4,
    checkpoints = 12,
  } = options
  if (losses.forecast && (losses.transport || losses.variance))
    throw new Error('svfm: FLoss penalises deviation from the path, so it cannot be combined with TLoss or VLoss')
  if (losses.forecast && task !== 'forecast') throw new Error('svfm: FLoss needs a forecasting task')
  const D = data.dim
  const n = data.n
  const standardise = options.standardise ?? !(task === 'endpoint' && D === 1)
  const shift = new Float64Array(D)
  let scale = 1
  if (standardise) {
    const pool = data.paths ?? data.x
    const rowsIn = pool.length / D
    for (let i = 0; i < rowsIn; i++) for (let j = 0; j < D; j++) shift[j] += pool[i * D + j] / rowsIn
    let ss = 0
    for (let i = 0; i < rowsIn; i++) for (let j = 0; j < D; j++) ss += (pool[i * D + j] - shift[j]) ** 2
    scale = Math.sqrt(ss / (rowsIn * D)) || 1
  }
  const toModel = (a: ArrayLike<number>) => Float64Array.from(a, (v, i) => (v - shift[i % D]) / scale)
  const xs = toModel(data.x)
  const labels = task === 'classification' && data.labels ? data.labels : new Int32Array(n)
  const classes =
    task === 'classification'
      ? Math.max(
          2,
          labels.reduce((m, v) => Math.max(m, v + 1), 0),
        )
      : 0
  const groups = data.groups ?? labels
  const context = data.context ?? null
  const C = context ? (data.contextDim ?? 0) : 0
  const model = svfm({
    dim: D,
    components,
    stochastic,
    selection,
    augment,
    context: C,
    hidden,
    layers,
    activation,
    classes,
    grid,
    stepSize,
    maxVariance,
    ...options.architecture,
  })
  const gridTimes = Float64Array.from({ length: grid + 1 }, (_, i) => i / grid)
  const S = model.S
  const K = components
  const endTargets = task === 'endpoint' && data.y ? toModel(data.y) : new Float64Array(0)
  let gridTargets: Float64Array | null = null
  if (task === 'forecast' && data.paths) {
    const M = data.paths.length / (n * D)
    gridTargets = interpolatePaths(toModel(data.paths), data.pathTimes ?? spaced(0, 1, M), n, D, Array.from(gridTimes))
  }
  const X = asTensor(xs, [n, D])
  const full: Batch = {
    x: X,
    c: context ? asTensor(context, [n, C]) : null,
    onehot:
      task === 'classification'
        ? asTensor(
            Array.from({ length: n * classes }, (_, q) => (labels[Math.floor(q / classes)] === q % classes ? 1 : 0)),
            [n, classes],
          )
        : null,
    targets: task === 'endpoint' ? asTensor(endTargets, [n, D]) : null,
    path: gridTargets ? asTensor(gridTargets, [n, grid + 1, D]) : null,
  }
  const obj = objective(model, losses)
  const root = keyFromPath(seed, 'lab', 'svfm', 'run')
  const B = Math.min(batchSize, n)
  const perEpoch = Math.ceil(n / B)
  let order: number[] = []
  const batchAt = (step: number): Batch => {
    const within = step % perEpoch
    if (within === 0) order = Array.from(toFlat(permutation(foldIn(root, 1000 + step / perEpoch), n)))
    const rows = tensor(order.slice(within * B, (within + 1) * B), { dtype: 'int32' })
    const pickRows = (v: Value | null) => (v ? take(v, rows, 0) : null)
    return {
      x: take(X, rows, 0),
      c: pickRows(full.c),
      onehot: pickRows(full.onehot),
      targets: pickRows(full.targets),
      path: pickRows(full.path),
    }
  }

  const shown = Int32Array.from(spaced(0, n - 1, Math.min(shownCount, n)).map(Math.round))
  const P = shown.length
  const shownX = Float64Array.from({ length: P * D }, (_, k) => xs[shown[Math.floor(k / D)] * D + (k % D)])
  const shownC = context
    ? Float64Array.from({ length: P * C }, (_, k) => context[shown[Math.floor(k / C)] * C + (k % C)])
    : null
  const real = realisation(foldIn(root, 2), P, S)
  let big = 0
  for (const v of xs) big = Math.max(big, Math.abs(v))
  if (gridTargets) for (const v of gridTargets) big = Math.max(big, Math.abs(v))
  for (const v of endTargets) big = Math.max(big, Math.abs(v))
  const box = Math.ceil(big * 1.25 * 2) / 2 || 1
  const fieldAxis = Float64Array.from(spaced(-box, box, fieldGrid))
  const rasterAxis = Float64Array.from(spaced(-box, box, D === 1 ? 61 : decisionGrid))
  const plane = (axis: Float64Array) => {
    const g = axis.length
    const pts = new Float64Array(g * g * 2)
    for (let i = 0; i < g; i++)
      for (let j = 0; j < g; j++) {
        pts[2 * (i * g + j)] = axis[j]
        pts[2 * (i * g + j) + 1] = axis[i]
      }
    return pts
  }
  const fieldPoints = D === 1 ? fieldAxis : plane(fieldAxis)
  const rasterPoints = D === 1 ? rasterAxis : plane(rasterAxis)
  const targets =
    task === 'endpoint'
      ? endTargets
      : gridTargets
        ? Float64Array.from({ length: P * (grid + 1) * D }, (_, q) => {
            const per = (grid + 1) * D
            return gridTargets[shown[Math.floor(q / per)] * per + (q % per)]
          })
        : new Float64Array(0)
  // Fields and π(t₀) over a plane are drawn at the mean context.
  const meanContext = (rows: number): Value | null => {
    if (!context) return null
    const avg = new Float64Array(C)
    for (let i = 0; i < n; i++) for (let j = 0; j < C; j++) avg[j] += context[i * C + j] / n
    return asTensor(
      Array.from({ length: rows * C }, (_, q) => avg[q % C]),
      [rows, C],
    )
  }

  const evaluate = (p: Params) => {
    const parts = obj(p, full)
    const q = parts.q
    let accuracy = Number.NaN
    if (task === 'classification') {
      const ll = flat(model.classLogLikelihoods(p, q)) // [n, K, classes]
      const lw = flat(q.logWeights[grid])
      let correct = 0
      for (let i = 0; i < n; i++) {
        let best = 0
        let bestP = -Infinity
        for (let c = 0; c < classes; c++) {
          let s = 0
          for (let k = 0; k < K; k++) s += Math.exp(lw[i * K + k] + ll[(i * K + k) * classes + c])
          if (s > bestP) {
            bestP = s
            best = c
          }
        }
        if (best === labels[i]) correct++
      }
      accuracy = correct / n
    }
    return {
      predictive: item(parts.predictive),
      transport: item(transportLoss(q)),
      variance: item(varianceLoss(q)),
      accuracy,
    }
  }

  const checkpoint = (step: number, p: Params): SvfmCheckpoint => {
    const all = evaluate(p)
    const realised = realisedPaths(model, p, shownX, shownC, real, stochastic ? 'sample' : 'mean', {
      rtol,
      atol: rtol * 1e-2,
      frames: framesPerInterval,
      batch: true,
      variance: false,
    })
    const q = model.propagate(p, asTensor(shownX, [P, D]), shownC ? asTensor(shownC, [P, C]) : null)
    const mixture = new Float64Array((grid + 1) * P * K * (2 * D + 1))
    for (let i = 0; i <= grid; i++) {
      const o = model.output(p, q, i)
      const w = flat(o.logWeights)
      const mu = flat(o.means)
      const ls = flat(o.logScales)
      for (let b = 0; b < P; b++)
        for (let k = 0; k < K; k++) {
          const at = ((i * P + b) * K + k) * (2 * D + 1)
          mixture[at] = Math.exp(w[b * K + k])
          for (let d = 0; d < D; d++) {
            mixture[at + 1 + d] = mu[(b * K + k) * D + d]
            mixture[at + 1 + D + d] = Math.exp(ls[(b * K + k) * D + d])
          }
        }
    }
    const g = fieldPoints.length / D
    const fieldStates = new Float64Array(K * g * S)
    for (let k = 0; k < K; k++)
      for (let r = 0; r < g; r++) for (let d = 0; d < D; d++) fieldStates[(k * g + r) * S + d] = fieldPoints[r * D + d]
    const z = asTensor(fieldStates, [K, g, S])
    const fieldC = meanContext(g)
    const fields: Float64Array[][] = Array.from({ length: K }, () => [])
    for (let i = 0; i <= grid; i++) {
      const mean = flat(model.moments(p, gridTimes[i], z, fieldC).mean)
      for (let k = 0; k < K; k++) {
        const f = new Float64Array(g * D)
        for (let r = 0; r < g; r++) for (let d = 0; d < D; d++) f[r * D + d] = mean[(k * g + r) * S + d]
        fields[k].push(f)
      }
    }
    const rg = rasterPoints.length / D
    const rasterX = asTensor(rasterPoints, [rg, D])
    const rasterC = meanContext(rg)
    const prior = K > 1 ? flat(exp(model.prior(p, model.lift(rasterX), rasterC))) : new Float64Array(0)
    let decision = new Float64Array(0)
    if (task === 'classification' && D === 2) {
      const qr = model.propagate(p, rasterX, rasterC)
      const ll = flat(model.classLogLikelihoods(p, qr))
      const lw = flat(qr.logWeights[grid])
      decision = Float64Array.from({ length: rg }, (_, r) => {
        let s = 0
        for (let k = 0; k < K; k++) s += Math.exp(lw[r * K + k] + ll[(r * K + k) * classes + 1])
        return s
      })
    }
    return {
      step,
      ...all,
      paths: realised.paths,
      weights: realised.weights,
      components: realised.components,
      mixture,
      fields,
      prior,
      decision,
      nfe: realised.nfe,
      batchNfe: realised.batchNfe,
    }
  }

  const frameTimes = Float64Array.from(
    { length: grid * framesPerInterval + 1 },
    (_, f) => f / (grid * framesPerInterval),
  )
  const start = model.init(foldIn(root, 0))
  const parameters = treeFlatten(start).leaves.reduce((s: number, l) => s + flat(l as Value).length, 0)
  const loss: number[] = []
  const wall: number[] = []
  const shots: SvfmCheckpoint[] = []
  let error: string | null = null
  const tr = trainer(learningRate, clipNorm, start)
  const every = Math.max(1, Math.round(steps / checkpoints))
  try {
    shots.push(checkpoint(0, tr.params))
  } catch (e) {
    error = describe(e)
  }
  for (let s = 1; s <= steps && error === null; s++) {
    const t0 = now()
    const b = batchAt(s - 1)
    try {
      const v = tr.step((p) => obj(p, b).total)
      if (!Number.isFinite(v)) throw new Error('the loss is not finite')
      loss.push(v)
      wall.push(now() - t0)
      if (s % every === 0 || s === steps) shots.push(checkpoint(s, tr.params))
    } catch (e) {
      error = describe(e)
    }
    yield from + ((to - from) * s) / steps
  }
  const run: SvfmRun = {
    task,
    steps,
    done: loss.length,
    finished: true,
    error,
    dim: D,
    stateDim: S,
    components: K,
    stochastic,
    selection,
    classes,
    parameters,
    data: xs,
    shift,
    scale,
    groups,
    shown,
    targets,
    gridTimes,
    frameTimes,
    box,
    fieldAxis,
    rasterAxis,
    loss: Float64Array.from(loss),
    wallMs: Float64Array.from(wall),
    checkpoints: shots,
  }
  return { run, model, params: loss.length > 0 ? tr.params : null }
}

/** A run's job, as the worker gets it: the data spec and the run options. */
export type SvfmJob = { data: DataSpec; options: SvfmRunOptions }

/** The run of a job (worker side), yielding the share done. */
export function* svfmJob(job: SvfmJob): Generator<number, SvfmRun> {
  return (yield* svfmTrain(buildData(job.data), job.options)).run
}

// ── The NFE study (§4.3, fig. 11) ───────────────────────────────────────────────────────────────────────────────────

/** One model of the study. */
export type NfeStudyModel = {
  label: string
  components?: number
  stochastic?: boolean
  selection?: ComponentSelection
  losses?: SvfmLossSettings
}

export type NfeStudyOptions = {
  models: readonly NfeStudyModel[]
  /** Training options shared by the models (their lattice member and losses come from the model). */
  training: SvfmRunOptions
  tolerances: readonly number[]
  /** Instances measured, evenly spaced over the data (default all, at most 1000). */
  instances?: number
  seed: number
}

export type NfeStudyResult = {
  label: string
  accuracy: number
  transport: number
  variance: number
  trainMs: number
  /** NFE of each instance solved alone, per tolerance. */
  perInstance: Int32Array[]
  /** NFE of every instance solved as one system, per tolerance. */
  batch: number[]
  /** The variance of each instance's realised field over the grid times (its VLoss). */
  fieldVariance: Float64Array
}

export type NfeStudy = {
  labels: string[]
  tolerances: number[]
  instances: Int32Array
  groups: Int32Array
  results: NfeStudyResult[]
  error: string | null
}

/**
 * Train each model in turn, then solve every instance's realised path alone by Dormand–Prince at each tolerance
 * (atol = rtol/100) and all of them as one system, with the variance of each path's field.
 */
export function* nfeStudy(data: SvfmRunData, options: NfeStudyOptions): Generator<number, NfeStudy> {
  const { models, training, tolerances, seed } = options
  const n = data.n
  const m = Math.min(options.instances ?? 1000, n)
  const instances = Int32Array.from({ length: m }, (_, i) => Math.round((i * (n - 1)) / Math.max(1, m - 1)))
  const groups = data.groups ? Int32Array.from(instances, (i) => data.groups![i]) : new Int32Array(m)
  const results: NfeStudyResult[] = []
  let error: string | null = null
  const M = models.length
  for (let k = 0; k < M && error === null; k++) {
    const spec = models[k]
    const t0 = now()
    const slot = (share: number) => (k + share) / M
    const trained = yield* svfmTrain(
      data,
      {
        ...training,
        components: spec.components ?? 1,
        stochastic: spec.stochastic ?? false,
        selection: spec.selection ?? 'pick-and-stick',
        losses: spec.losses ?? {},
        seed: seed + k,
        shown: 8,
        checkpoints: 1,
      },
      slot(0),
      slot(0.5),
    )
    const { run, model, params } = trained
    if (run.error || !params) {
      error = spec.label + ': ' + (run.error ?? 'no training steps')
      break
    }
    const trainMs = now() - t0
    const D = run.dim
    const xs = Float64Array.from({ length: m * D }, (_, q) => run.data[instances[Math.floor(q / D)] * D + (q % D)])
    const C = data.context ? (data.contextDim ?? 0) : 0
    const cs = data.context
      ? Float64Array.from({ length: m * C }, (_, q) => data.context![instances[Math.floor(q / C)] * C + (q % C)])
      : null
    const real = realisation(keyFromPath(seed, 'lab', 'svfm', 'study', k), m, model.S)
    const mode: Mode = model.o.stochastic ? 'sample' : 'mean'
    const perInstance: Int32Array[] = []
    const batch: number[] = []
    for (let j = 0; j < tolerances.length; j++) {
      const rtol = tolerances[j]
      const w = realisedPaths(model, params, xs, cs, real, mode, {
        rtol,
        atol: rtol * 1e-2,
        frames: 0,
        batch: true,
        variance: false,
      })
      perInstance.push(w.nfe)
      batch.push(w.batchNfe)
      yield slot(0.5 + (0.45 * (j + 1)) / tolerances.length)
    }
    const fieldVariance = realisedPaths(model, params, xs, cs, real, mode, {
      rtol: 1e-4,
      atol: 1e-6,
      frames: 0,
      batch: false,
      variance: true,
    }).fieldVariance
    const shot = run.checkpoints[run.checkpoints.length - 1]
    results.push({
      label: spec.label,
      accuracy: shot?.accuracy ?? Number.NaN,
      transport: shot?.transport ?? Number.NaN,
      variance: shot?.variance ?? Number.NaN,
      trainMs,
      perInstance,
      batch,
      fieldVariance,
    })
    yield slot(1)
  }
  return { labels: models.map((s) => s.label), tolerances: [...tolerances], instances, groups, results, error }
}

/** A study's job, as the worker gets it. */
export type NfeJob = { data: DataSpec; study: NfeStudyOptions }

/** The study of a job (worker side), yielding the share done. */
export function* nfeJob(job: NfeJob): Generator<number, NfeStudy> {
  return yield* nfeStudy(buildData(job.data), job.study)
}
