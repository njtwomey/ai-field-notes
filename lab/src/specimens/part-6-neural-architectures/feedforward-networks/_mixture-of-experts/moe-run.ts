/**
 * The mixture-of-experts showcase's model and training run. Experts are linear maps or one-hidden-layer tanh MLPs
 * (all experts evaluated on every row, then combined), the gate a linear router routed by omai-engine's softmax,
 * top-k, noisy top-k, Switch or expert-choice routing, or a two-level softmax (hierarchical). Two objectives: the
 * classic mixture likelihood (each expert a Gaussian or Bernoulli component) or the blended output of a sparse layer.
 * Gradient training (Adam via `minimizer`, or L-BFGS) adds omai-engine's loadBalancingLoss and routerZLoss; EM is
 * omai-engine's mixtureOfExpertsAlgorithm, which covers linear-Gaussian experts with a softmax gate.
 */
import { adjustedRandScore } from 'omai-engine/metrics'
import { mixtureOfExpertsAlgorithm, moeExpertMeans, moeGate, type MoeParameters } from 'omai-engine/mixture'
import { blocks, type Params } from 'omai-engine/nn'
import { adam, lbfgsAlgorithm, minimizer } from 'omai-engine/optim'
import { foldIn, keyFromPath, normal, type Key } from 'omai-engine/random'
import {
  add,
  div,
  exp,
  item,
  log,
  logsumexp,
  matmul,
  mean,
  mul,
  ones,
  ravel,
  reshape,
  softplus,
  square,
  sub,
  sum,
  swapaxes,
  tanh,
  tensor,
  toArray,
  toFlat,
  zeros,
  type Value,
} from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'
import { regimeData, SETS, type SetName } from './regimes'

export type GateKind = 'softmax' | 'top-k' | 'noisy-top-k' | 'switch' | 'expert-choice' | 'hierarchical'
export type ExpertKind = 'linear' | 'mlp'
export type Objective = 'mixture' | 'blend'
export type Method = 'em' | 'adam' | 'lbfgs'

/** Everything a run depends on. */
export interface MoeRunInput {
  readonly dataset: SetName
  readonly expert: ExpertKind
  readonly experts: number
  readonly objective: Objective
  readonly gate: GateKind
  readonly k: number
  readonly temperature: number
  /** 0: no capacity limit. */
  readonly capacityFactor: number
  readonly method: Method
  readonly memory: number
  readonly steps: number
  readonly balance: number
  readonly z: number
  readonly stepSize: number
  readonly seed: number
}

const HIDDEN = 16
const LOG_SQRT_2PI = 0.5 * Math.log(2 * Math.PI)

/** Why the settings cannot train, or null. */
export function problemOf(s: MoeRunInput): string | null {
  if (s.gate === 'hierarchical' && s.experts % 2 !== 0)
    return 'the hierarchical gate splits the experts into two equal groups: choose an even N'
  if (s.method === 'em') {
    const ok =
      s.expert === 'linear' &&
      s.gate === 'softmax' &&
      s.objective === 'mixture' &&
      SETS[s.dataset].task === 'regression'
    if (!ok)
      return "EM here is omai-engine's mixtureOfExpertsAlgorithm: linear experts, a softmax gate, the mixture likelihood and regression data"
  }
  return null
}

/** The parameters of a gradient-trained mixture. */
interface MoeParams {
  readonly gate: { readonly w: Value; readonly b: Value }
  readonly groups?: { readonly w: Value; readonly b: Value }
  readonly noise?: { readonly w: Value }
  readonly experts:
    | { readonly w: Value; readonly b: Value }
    | { readonly w1: Value; readonly b1: Value; readonly w2: Value; readonly b2: Value }
  readonly logVar?: Value
}

/** Seeded initial parameters; linear experts start on chords at quantiles of the targets (regression). */
function initParams(s: MoeRunInput, d: number, y: readonly number[], key: Key): MoeParams {
  const E = s.experts
  const task = SETS[s.dataset].task
  const r = (j: number, shape: number[], scale: number) => mul(normal(foldIn(key, j), shape), scale)
  const sorted = [...y].sort((a, b) => a - b)
  const quantile = (q: number) => sorted[Math.min(sorted.length - 1, Math.floor(q * sorted.length))] ?? 0
  const m = y.reduce((a, v) => a + v, 0) / Math.max(1, y.length)
  const variance = y.reduce((a, v) => a + (v - m) ** 2, 0) / Math.max(1, y.length)
  return {
    gate: { w: r(0, [E, d], 0.5), b: zeros([E]) },
    ...(s.gate === 'hierarchical' ? { groups: { w: r(1, [2, d], 0.5), b: zeros([2]) } } : {}),
    ...(s.gate === 'noisy-top-k' ? { noise: { w: r(2, [E, d], 0.1) } } : {}),
    experts:
      s.expert === 'linear'
        ? {
            w: r(3, [E, d], 0.5),
            b:
              task === 'regression'
                ? add(tensor(Array.from({ length: E }, (_, e) => quantile((e + 0.5) / E))), r(4, [E], 0.1))
                : r(4, [E], 0.5),
          }
        : {
            w1: r(3, [E, HIDDEN, d], 1 / Math.sqrt(d)),
            b1: r(4, [E, HIDDEN], 0.5),
            w2: r(5, [E, HIDDEN], 1 / Math.sqrt(HIDDEN)),
            b2: task === 'regression' ? add(tensor(Array.from({ length: E }, () => m)), r(6, [E], 0.1)) : zeros([E]),
          },
    ...(s.objective === 'mixture' && task === 'regression'
      ? { logVar: tensor(Array.from({ length: E }, () => Math.log(Math.max(1e-3, variance / E)))) }
      : {}),
  }
}

/** Expert outputs [n, E]: means (regression) or log-odds (classification). */
function expertOutputs(s: MoeRunInput, p: MoeParams, x: Value): Value {
  const E = s.experts
  const n = x.shape[0] ?? 0
  const ex = p.experts
  if ('w' in ex) return add(matmul(x, swapaxes(ex.w, 0, 1)), ex.b)
  const d = x.shape[1] ?? 1
  const hidden = tanh(add(matmul(x, swapaxes(reshape(ex.w1, [E * HIDDEN, d]), 0, 1)), reshape(ex.b1, [E * HIDDEN])))
  return add(sum(mul(reshape(hidden, [n, E, HIDDEN]), ex.w2), 2), ex.b2)
}

/** A routing and what capacity dropped. */
interface Routed {
  readonly logits: Value
  readonly routing: blocks.Routing
  /** The share of chosen (row, expert) pairs dropped by capacity. */
  readonly dropped: number
}

/** Keep, per expert, the first `capacity` rows dispatched to it (GShard's order); the rest are dropped. */
function capped(routing: blocks.Routing, capacity: number): { routing: blocks.Routing; dropped: number } {
  const [n = 0, E = 0] = routing.dispatch.shape
  const d = toFlat(routing.dispatch)
  const keep = new Float64Array(n * E)
  let before = 0
  let after = 0
  for (let e = 0; e < E; e++) {
    let used = 0
    for (let i = 0; i < n; i++) {
      if ((d[i * E + e] ?? 0) <= 0) continue
      before++
      if (used < capacity) {
        keep[i * E + e] = 1
        used++
        after++
      }
    }
  }
  const mask = tensor(Array.from({ length: n }, (_, i) => Array.from(keep.slice(i * E, (i + 1) * E))))
  return {
    routing: { weights: mul(routing.weights, mask), probs: routing.probs, dispatch: mask },
    dropped: before > 0 ? 1 - after / before : 0,
  }
}

/** Route rows [n, d]: `capacity` applies the capacity factor; `key` (training) draws the noisy gate's noise. */
function route(s: MoeRunInput, p: MoeParams, x: Value, options: { capacity: boolean; key?: Key }): Routed {
  const E = s.experts
  const n = x.shape[0] ?? 0
  const logits = div(add(matmul(x, swapaxes(p.gate.w, 0, 1)), p.gate.b), s.temperature)
  const cf = options.capacity ? s.capacityFactor : 0
  const k = Math.min(s.k, E)
  const limit = (r: blocks.Routing): Routed => {
    if (cf <= 0) return { logits, routing: r, dropped: 0 }
    const c = capped(r, Math.ceil((cf * n * k) / E))
    return { logits, routing: c.routing, dropped: c.dropped }
  }
  switch (s.gate) {
    case 'softmax':
      return { logits, routing: blocks.softmaxRouting(logits), dropped: 0 }
    case 'top-k':
      return limit(blocks.topKRouting(logits, k))
    case 'noisy-top-k': {
      const noise = matmul(x, swapaxes(p.noise?.w ?? zeros([E, x.shape[1] ?? 1]), 0, 1))
      return limit(
        blocks.noisyTopKRouting(
          logits,
          noise,
          k,
          options.key === undefined ? { training: false } : { key: options.key },
        ),
      )
    }
    case 'switch': {
      const routing = blocks.switchRouting(logits, cf > 0 ? cf : E)
      return { logits, routing, dropped: 1 - toFlat(routing.dispatch).reduce((a, v) => a + v, 0) / Math.max(1, n) }
    }
    case 'expert-choice':
      return {
        logits,
        routing: blocks.expertChoiceRouting(logits, Math.ceil(((n * k) / E) * (cf > 0 ? cf : 1))),
        dropped: 0,
      }
    case 'hierarchical': {
      const g = p.groups ?? { w: zeros([2, x.shape[1] ?? 1]), b: zeros([2]) }
      const top = blocks.softmaxRouting(div(add(matmul(x, swapaxes(g.w, 0, 1)), g.b), s.temperature)).weights
      const inner = blocks.softmaxRouting(reshape(logits, [n * 2, E / 2])).weights
      const weights = reshape(mul(reshape(inner, [n, 2, E / 2]), reshape(top, [n, 2, 1])), [n, E])
      return { logits, routing: { weights, probs: weights, dispatch: ones([n, E]) }, dropped: 0 }
    }
  }
}

/** The data loss of a routing: the mean negative log-likelihood of the mixture, or the loss of the blend. */
function dataLoss(s: MoeRunInput, p: MoeParams, out: Value, weights: Value, y: Value): Value {
  const task = SETS[s.dataset].task
  const col = reshape(y, [y.shape[0] ?? 0, 1])
  if (s.objective === 'mixture') {
    const logW = log(add(weights, 1e-12))
    let logLik: Value
    if (task === 'regression') {
      const logVar = p.logVar ?? zeros([s.experts])
      logLik = sub(mul(div(square(sub(col, out)), exp(logVar)), -0.5), add(mul(logVar, 0.5), LOG_SQRT_2PI))
    } else {
      // log σ(η) for y = 1 and log σ(−η) for y = 0: −softplus(∓η).
      logLik = mul(add(mul(softplus(mul(out, -1)), col), mul(softplus(out), sub(1, col))), -1)
    }
    return mul(mean(logsumexp(add(logW, logLik), 1)), -1)
  }
  const blend = sum(mul(weights, out), 1)
  if (task === 'regression') return mean(square(sub(y, blend)))
  return mean(sub(softplus(blend), mul(y, blend)))
}

/** One recorded step of training: the data loss, the auxiliary losses and the routing's statistics. */
export interface MoeHistory {
  readonly step: number[]
  readonly loss: number[]
  readonly balance: number[]
  readonly z: number[]
  readonly entropy: number[]
  /** Per step, each expert's share of the assignments (dense gates: its mean weight). */
  readonly load: number[][]
  readonly idle: number[]
  readonly dropped: number[]
  readonly agreement: number[]
}

/** A checkpoint: its step and the parameters (flat for gradient runs, the EM parameters otherwise). */
export interface MoeCheckpoint {
  readonly step: number
  readonly theta?: number[]
  readonly em?: MoeParameters
}

export interface MoeRun {
  readonly input: MoeRunInput
  readonly history: MoeHistory
  readonly checkpoints: MoeCheckpoint[]
}

/** The mixture evaluated on rows: gate weights, expert outputs, the prediction and each row's top expert. */
export interface MoeFit {
  /** [n][E] gate weights. */
  readonly gate: number[][]
  /** [n][E] expert means (regression) or P(y = 1) (classification). */
  readonly experts: number[][]
  /** E[y | x] (regression) or P(y = 1 | x) (classification). */
  readonly prediction: number[]
  readonly assignment: number[]
}

const argmaxRows = (rows: readonly (readonly number[])[]) => rows.map((r) => r.indexOf(Math.max(...r)))
const sigmoid = (v: number) => 1 / (1 + Math.exp(-v))

/** Evaluate a checkpoint on rows (no capacity limit, no noise: the gate's own preferences). */
export function moeFit(input: MoeRunInput, checkpoint: MoeCheckpoint, x: readonly (readonly number[])[]): MoeFit {
  const task = SETS[input.dataset].task
  if (checkpoint.em) {
    const gate = moeGate(
      x.map((r) => [...r]),
      checkpoint.em.gate,
    )
    const means = moeExpertMeans(
      x.map((r) => [...r]),
      checkpoint.em.experts,
    )
    return {
      gate,
      experts: means,
      prediction: gate.map((g, i) => g.reduce((a, w, e) => a + w * (means[i]?.[e] ?? 0), 0)),
      assignment: argmaxRows(gate),
    }
  }
  const p = paramsOf(input, checkpoint.theta ?? [])
  const X = tensor(x.map((r) => [...r]))
  const r = route(input, p, X, { capacity: false })
  const out = toArray(expertOutputs(input, p, X)) as number[][]
  const gate = toArray(r.routing.weights) as number[][]
  const experts = task === 'regression' ? out : out.map((row) => row.map(sigmoid))
  const prediction = gate.map((g, i) => {
    const row = out[i] ?? []
    if (input.objective === 'blend' && task === 'classification')
      return sigmoid(g.reduce((a, w, e) => a + w * (row[e] ?? 0), 0))
    const total =
      input.objective === 'mixture'
        ? Math.max(
            1e-12,
            g.reduce((a, w) => a + w, 0),
          )
        : 1
    return g.reduce((a, w, e) => a + w * (experts[i]?.[e] ?? 0), 0) / total
  })
  return { gate, experts, prediction, assignment: argmaxRows(gate) }
}

const template = (input: MoeRunInput) => {
  const set = SETS[input.dataset]
  return initParams(input, set.dims, [0, 1], keyFromPath(0, 'lab/moe-template'))
}

/** The parameters of a gradient run's checkpoint, from its flat vector. */
function paramsOf(input: MoeRunInput, theta: readonly number[]): MoeParams {
  return ravel(template(input) as unknown as Params).unravel(theta) as unknown as MoeParams
}

const entropyOf = (rows: readonly (readonly number[])[]) =>
  rows.reduce((a, r) => a - r.reduce((b, w) => b + (w > 0 ? w * Math.log(w) : 0), 0), 0) / Math.max(1, rows.length)

/** Train; yields the share done and returns the history and checkpoints. */
export function* moeRun(input: MoeRunInput): Generator<number, MoeRun> {
  const data = regimeData(input.dataset)
  const X = tensor(data.x)
  const Y = tensor(data.y)
  const E = input.experts
  const steps = Math.max(1, input.steps)
  const every = Math.max(1, Math.round(steps / (input.method === 'em' ? 40 : 60)))
  const history: MoeHistory = {
    step: [],
    loss: [],
    balance: [],
    z: [],
    entropy: [],
    load: [],
    idle: [],
    dropped: [],
    agreement: [],
  }
  const checkpoints: MoeCheckpoint[] = []
  const agreement = (assign: readonly number[]) => adjustedRandScore(data.regime, [...assign]).estimate.value
  const push = (
    t: number,
    loss: number,
    balance: number,
    zl: number,
    probs: number[][],
    load: number[],
    dropped: number,
    assign: number[],
  ) => {
    history.step.push(t)
    history.loss.push(loss)
    history.balance.push(balance)
    history.z.push(zl)
    history.entropy.push(entropyOf(probs))
    history.load.push(load)
    history.idle.push(load.filter((l) => l < 0.01).length)
    history.dropped.push(dropped)
    history.agreement.push(agreement(assign))
  }

  if (input.method === 'em') {
    const alg = mixtureOfExpertsAlgorithm(data.x, data.y, { nExperts: E }, keyFromPath(input.seed, 'lab/moe-em'))
    for (const s of iterate(alg, { seed: 0, maxSteps: steps })) {
      const last = s.status !== undefined || s.t >= steps
      if (s.t % every === 0 || last) {
        const em: MoeParameters = {
          gate: s.state.gate.map((r) => [...r]),
          experts: s.state.experts.map((r) => [...r]),
          variances: [...s.state.variances],
        }
        const gate = moeGate(data.x, em.gate)
        const logits = tensor(gate.map((g) => g.map((w) => Math.log(Math.max(1e-300, w)))))
        const routing = blocks.softmaxRouting(logits)
        const means = moeExpertMeans(data.x, em.experts)
        // The mean negative log-likelihood of the parameters at this step.
        const nll =
          -data.y.reduce((a, y, i) => {
            const terms = gate[i]?.map(
              (w, e) =>
                Math.log(Math.max(1e-300, w)) -
                0.5 * Math.log(2 * Math.PI * (em.variances[e] ?? 1)) -
                (0.5 * (y - (means[i]?.[e] ?? 0)) ** 2) / (em.variances[e] ?? 1),
            ) ?? [0]
            const m = Math.max(...terms)
            return a + m + Math.log(terms.reduce((b, v) => b + Math.exp(v - m), 0))
          }, 0) / data.y.length
        const load = Array.from({ length: E }, (_, e) => gate.reduce((a, g) => a + (g[e] ?? 0), 0) / gate.length)
        push(
          s.t,
          nll,
          item(blocks.loadBalancingLoss(routing)),
          item(blocks.routerZLoss(logits)),
          gate,
          load,
          0,
          argmaxRows(gate),
        )
        checkpoints.push({ step: s.t, em })
        yield s.t / steps
      }
      if (last) break
    }
    return { input, history, checkpoints }
  }

  const p0 = initParams(input, SETS[input.dataset].dims, data.y, keyFromPath(input.seed, 'lab/moe'))
  let calls = 0
  const objective = (q: MoeParams): Value => {
    const key = foldIn(keyFromPath(input.seed, 'lab/moe-noise'), calls++)
    const r = route(input, q, X, { capacity: true, key })
    let loss = dataLoss(input, q, expertOutputs(input, q, X), r.routing.weights, Y)
    if (input.balance > 0) loss = add(loss, mul(blocks.loadBalancingLoss(r.routing), input.balance))
    if (input.z > 0) loss = add(loss, mul(blocks.routerZLoss(r.logits), input.z))
    return loss
  }
  const record = (t: number, q: MoeParams) => {
    const r = route(input, q, X, { capacity: true })
    const weights = toArray(r.routing.weights) as number[][]
    const dispatch = toArray(r.routing.dispatch) as number[][]
    const dense = input.gate === 'softmax' || input.gate === 'hierarchical'
    const total = dispatch.reduce((a, row) => a + row.reduce((b, v) => b + v, 0), 0)
    const load = Array.from({ length: E }, (_, e) =>
      dense
        ? weights.reduce((a, w) => a + (w[e] ?? 0), 0) / weights.length
        : dispatch.reduce((a, row) => a + (row[e] ?? 0), 0) / Math.max(1, total),
    )
    push(
      t,
      item(dataLoss(input, q, expertOutputs(input, q, X), r.routing.weights, Y)),
      item(blocks.loadBalancingLoss(r.routing)),
      item(blocks.routerZLoss(r.logits)),
      toArray(r.routing.probs) as number[][],
      load,
      r.dropped,
      argmaxRows(weights),
    )
    checkpoints.push({ step: t, theta: Array.from(ravel(q as unknown as Params).flat) })
  }
  const steps1 = (t: number, status: unknown) => status !== undefined || t >= steps
  if (input.method === 'lbfgs') {
    const unravel = ravel(p0 as unknown as Params).unravel
    for (const s of iterate(
      lbfgsAlgorithm((q) => objective(q as unknown as MoeParams), p0 as unknown as Params, { memory: input.memory }),
      { seed: 0, maxSteps: steps },
    )) {
      const last = steps1(s.t, s.status)
      if (s.t % every === 0 || last) {
        record(s.t, unravel(s.state.x) as unknown as MoeParams)
        yield s.t / steps
      }
      if (last) break
    }
  } else {
    for (const s of iterate(
      minimizer(
        (q) => objective(q as unknown as MoeParams),
        p0 as unknown as Params,
        adam({ learningRate: input.stepSize }),
      ),
      { seed: 0, maxSteps: steps },
    )) {
      const last = steps1(s.t, s.status)
      if (s.t % every === 0 || last) {
        record(s.t, s.state.params as unknown as MoeParams)
        yield s.t / steps
      }
      if (last) break
    }
  }
  return { input, history, checkpoints }
}
