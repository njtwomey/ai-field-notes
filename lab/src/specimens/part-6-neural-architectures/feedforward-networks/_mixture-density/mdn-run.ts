/**
 * The mixture density figures' training run, composed from omai-engine calls (the figure-specific run of gap TR-1):
 * two inverse problems with their truths (Bishop's x = t + 0.3 sin 2πt + ε, and the joint angles of a two-link arm
 * from its hand position), an MDN with a K-component diagonal Gaussian head (`mixtureDensityNll`, σ = 10⁻³ + exp s)
 * and the squared-error network of the same tanh body, both on standardised inputs from Xavier-uniform weights,
 * trained side by side by full-batch Adam (gradients clipped to norm 10, `minimizer`) or full-batch L-BFGS
 * (`lbfgsAlgorithm`). The run keeps the flat parameters of both at about 50 checkpoints and the training curves about
 * 200 times; the page rebuilds the networks from the flat vectors with {@link networks}. Plain arrays only, so the run
 * crosses from the worker as it is.
 */
import { mixtureDensityNll, mse } from 'omai-engine/losses'
import { mlp, Tanh, xavierUniform, type Module, type Params } from 'omai-engine/nn'
import { adam, chain, clipByGlobalNorm, lbfgs, lbfgsAlgorithm, minimizer } from 'omai-engine/optim'
import { foldIn, keyFromPath, normal, uniform, type Key } from 'omai-engine/random'
import { brentq } from 'omai-engine/numerics/roots'
import {
  add,
  exp,
  item,
  neg,
  ravel,
  reshape,
  sliceAxis,
  softmax,
  tensor,
  toArray,
  toFlat,
  treeMap,
  type Value,
  zeros,
} from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'

/** The floor added to every component standard deviation, σ = floor + exp(s). */
export const SCALE_FLOOR = 1e-3

/** The two inverse problems. */
export type MdnProblem = 'bishop' | 'arm'

/** The data of a run: the problem, its size, the noise on the input and the seed of the draw. */
export interface MdnDataSpec {
  readonly problem: MdnProblem
  readonly n: number
  readonly noise: number
  readonly seed: number
}

/** Adam with a step size (gradients clipped to norm 10), or L-BFGS with its memory; both on the whole set. */
export type MdnMethod =
  { readonly method: 'adam'; readonly stepSize: number } | { readonly method: 'lbfgs'; readonly memory: number }

/** What one run needs (plain data, so it crosses to the worker). */
export interface MdnRunInput {
  readonly data: MdnDataSpec
  readonly components: number
  readonly hidden: readonly number[]
  readonly method: MdnMethod
  readonly steps: number
  readonly seed: number
}

/** The training curves, on the whole training set. */
export interface MdnHistory {
  readonly step: number[]
  /** The MDN's negative log-likelihood per point. */
  readonly nll: number[]
  /** The squared-error network's, as a Gaussian around its output with its residual variance. */
  readonly meanNll: number[]
  /** The squared error of the MDN's mean E[y | x]. */
  readonly mse: number[]
  /** The squared error of the squared-error network. */
  readonly meanMse: number[]
}

/** One checkpoint: both networks' flat parameters. */
export interface MdnCheckpoint {
  readonly step: number
  readonly mixture: number[]
  readonly mean: number[]
}

/** The finished run. */
export interface MdnRun {
  readonly input: MdnRunInput
  /** The steps taken (fewer than asked when L-BFGS converged or a network diverged). */
  readonly steps: number
  /** The input standardisation: the network sees (x − shift) / scale per column. */
  readonly shift: number[]
  readonly scale: number[]
  readonly history: MdnHistory
  readonly checkpoints: MdnCheckpoint[]
}

// ── The inverse problems ─────────────────────────────────────────────────────────────────────────────────────────────

/** Bishop's forward map x = t + 0.3 sin(2πt), whose inverse has three branches in the middle. */
export const bishopForward = (t: number): number => t + 0.3 * Math.sin(2 * Math.PI * t)

/** The two-link arm's links. */
export const ARM_LENGTHS: readonly [number, number] = [0.8, 0.5]
/** The prior box of the arm's angles: shoulder θ₁ ∈ [0, 1.8], elbow θ₂ ∈ [−2.4, 2.4]. */
export const ARM_BOX = { t1: [0, 1.8], t2: [-2.4, 2.4] } as const

/** The elbow and the hand of the arm at the angles (θ₁ from the x axis, θ₂ relative to the first link). */
export function armJoints(angles: readonly number[]): { elbow: [number, number]; hand: [number, number] } {
  const [l1, l2] = ARM_LENGTHS
  const a = angles[0] ?? 0
  const b = a + (angles[1] ?? 0)
  const elbow: [number, number] = [l1 * Math.cos(a), l1 * Math.sin(a)]
  return { elbow, hand: [elbow[0] + l2 * Math.cos(b), elbow[1] + l2 * Math.sin(b)] }
}

/** The data: inputs x [n][d] and targets y [n][D] (Bishop: d = D = 1; the arm: the hand and the angles, d = D = 2). */
export function mdnData(spec: MdnDataSpec): { x: number[][]; y: number[][] } {
  const root = keyFromPath(spec.seed, 'lab-mdn', spec.problem)
  if (spec.problem === 'bishop') {
    const t = toFlat(uniform(foldIn(root, 0), [spec.n]))
    const e = toFlat(normal(foldIn(root, 1), [spec.n]))
    return { x: t.map((v, i) => [bishopForward(v) + spec.noise * (e[i] ?? 0)]), y: t.map((v) => [v]) }
  }
  const u = toArray(uniform(foldIn(root, 0), [spec.n, 2])) as number[][]
  const e = toArray(normal(foldIn(root, 1), [spec.n, 2])) as number[][]
  const angles = u.map(([a = 0, b = 0]) => [
    ARM_BOX.t1[0] + (ARM_BOX.t1[1] - ARM_BOX.t1[0]) * a,
    ARM_BOX.t2[0] + (ARM_BOX.t2[1] - ARM_BOX.t2[0]) * b,
  ])
  const x = angles.map((ang, i) => {
    const { hand } = armJoints(ang)
    return [hand[0] + spec.noise * (e[i]?.[0] ?? 0), hand[1] + spec.noise * (e[i]?.[1] ?? 0)]
  })
  return { x, y: angles }
}

/** Every t in [0, 1] with t + 0.3 sin 2πt = x: brackets on a grid, each refined by Brent's method. */
export function bishopSolutions(x: number): number[] {
  const g = (t: number) => bishopForward(t) - x
  const out: number[] = []
  const m = 200
  for (let i = 0; i < m; i++) {
    const a = i / m
    const b = (i + 1) / m
    const ga = g(a)
    const gb = g(b)
    if (ga === 0) out.push(a)
    else if (ga * gb < 0) out.push(brentq(g, a, b).root)
  }
  if (g(1) === 0) out.push(1)
  return out
}

/**
 * The exact posterior p(t | x) ∝ N(x; t + 0.3 sin 2πt, σ²) on t ∈ [0, 1] (zero outside), at the points ts, with
 * its normaliser by the trapezoid rule on a fine grid; and the conditional mean E[t | x] the same way.
 */
export function bishopPosterior(x: number, noise: number, ts: readonly number[]): { density: number[]; mean: number } {
  const m = 2001
  const grid = Array.from({ length: m }, (_, i) => i / (m - 1))
  const like = (t: number) => Math.exp(-0.5 * ((x - bishopForward(t)) / noise) ** 2) / (noise * Math.sqrt(2 * Math.PI))
  const w = grid.map(like)
  const trap = (f: readonly number[]) => f.reduce((a, v, i) => a + (i === 0 || i === m - 1 ? 0.5 : 1) * v, 0) / (m - 1)
  const z = trap(w) || 1
  return {
    density: ts.map((t) => (t < 0 || t > 1 ? 0 : like(t) / z)),
    mean: trap(w.map((v, i) => v * (grid[i] ?? 0))) / z,
  }
}

/** The arm's angles that put the hand at the target, inside the prior box: the elbow bent either way. */
export function armSolutions(target: readonly [number, number]): number[][] {
  const [l1, l2] = ARM_LENGTHS
  const [px, py] = target
  const c = (px * px + py * py - l1 * l1 - l2 * l2) / (2 * l1 * l2)
  if (c < -1 || c > 1) return []
  const out: number[][] = []
  for (const sign of [1, -1]) {
    const t2 = sign * Math.acos(c)
    const t1 = Math.atan2(py, px) - Math.atan2(l2 * Math.sin(t2), l1 + l2 * Math.cos(t2))
    if (t1 >= ARM_BOX.t1[0] && t1 <= ARM_BOX.t1[1] && t2 >= ARM_BOX.t2[0] && t2 <= ARM_BOX.t2[1]) out.push([t1, t2])
  }
  return out
}

// ── The networks ─────────────────────────────────────────────────────────────────────────────────────────────────────

/** The two networks of a run: the MDN (head K(1 + 2D)) and the squared-error network (head D), same body. */
export interface MdnNetworks {
  readonly mixture: Module
  readonly mean: Module
  /** Rebuild a parameter tree from a flat vector (the order of `ravel`). */
  readonly unravelMixture: (flat: ArrayLike<number>) => Params
  readonly unravelMean: (flat: ArrayLike<number>) => Params
  readonly inputs: number
  readonly outputs: number
  readonly components: number
}

/** Xavier-uniform weights and zero biases for a network, drawn from `key`. */
function xavierParams(net: Module, key: Key): Params {
  let i = 0
  return treeMap((leaf: Value) => {
    const shape = [...leaf.shape]
    i++
    return shape.length === 2 ? xavierUniform(foldIn(key, i), shape) : zeros(shape)
  }, net.initParams(key))
}

/** The two networks for d inputs and D outputs. */
export function networks(inputs: number, outputs: number, components: number, hidden: readonly number[]): MdnNetworks {
  const body = [inputs, ...hidden]
  const make = (head: number) => mlp([...body, head], { activation: () => new Tanh(), key: keyFromPath(0, 'template') })
  const mixture = make(components * (1 + 2 * outputs))
  const mean = make(outputs)
  return {
    mixture,
    mean,
    unravelMixture: ravel(mixture.params).unravel,
    unravelMean: ravel(mean.params).unravel,
    inputs,
    outputs,
    components,
  }
}

/** The mixture head of raw outputs [n, K(1 + 2D)]: logits [n, K], means and scales [n, K, D]. */
export function mixtureHead(out: Value, components: number, outputs: number) {
  const K = components
  const D = outputs
  const n = out.shape[0] ?? 0
  return {
    logits: sliceAxis(out, 1, 0, K),
    means: reshape(sliceAxis(out, 1, K, K + K * D), [n, K, D]),
    scales: add(exp(reshape(sliceAxis(out, 1, K + K * D, K + 2 * K * D), [n, K, D])), SCALE_FLOOR),
  }
}

/** Standardised inputs as a tensor. */
const standardised = (x: readonly (readonly number[])[], shift: readonly number[], scale: readonly number[]) =>
  tensor(x.map((r) => r.map((v, j) => (v - (shift[j] ?? 0)) / (scale[j] ?? 1))))

/** The mixture at each input row: weights [n][K], means and scales [n][K][D]. */
export function mixtureAt(
  nets: MdnNetworks,
  flat: ArrayLike<number>,
  x: readonly (readonly number[])[],
  run: Pick<MdnRun, 'shift' | 'scale'>,
) {
  const out = nets.mixture.apply(nets.unravelMixture(flat), standardised(x, run.shift, run.scale))
  const h = mixtureHead(out, nets.components, nets.outputs)
  return {
    weights: toArray(softmax(h.logits, 1)) as number[][],
    means: toArray(h.means) as number[][][],
    scales: toArray(h.scales) as number[][][],
  }
}

/** The squared-error network's prediction at each input row, [n][D]. */
export function meanAt(
  nets: MdnNetworks,
  flat: ArrayLike<number>,
  x: readonly (readonly number[])[],
  run: Pick<MdnRun, 'shift' | 'scale'>,
): number[][] {
  return toArray(nets.mean.apply(nets.unravelMean(flat), standardised(x, run.shift, run.scale))) as number[][]
}

/** One mixture row: its weights [K], means and scales [K][D]. */
export interface MixtureRow {
  readonly weights: readonly number[]
  readonly means: readonly (readonly number[])[]
  readonly scales: readonly (readonly number[])[]
}

/** The mixture's mean Σ_k π_k μ_k of each row. */
export function mixtureMean(mix: { weights: number[][]; means: number[][][] }): number[][] {
  return mix.weights.map((w, i) => {
    const mu = mix.means[i] ?? []
    const D = mu[0]?.length ?? 0
    return Array.from({ length: D }, (_, d) => w.reduce((a, wk, k) => a + wk * (mu[k]?.[d] ?? 0), 0))
  })
}

/** log p(y | row) at many points y [m][D] of one mixture row, by one `mixtureDensityNll` call (rows repeated). */
export function rowLogDensity(row: MixtureRow, ys: readonly (readonly number[])[]): number[] {
  const lw = row.weights.map((w) => Math.log(Math.max(w, 1e-300)))
  const n = ys.length
  const logits = Array.from({ length: n }, () => lw)
  const mu = Array.from({ length: n }, () => row.means.map((m) => [...m]))
  const sd = Array.from({ length: n }, () => row.scales.map((s) => [...s]))
  return toFlat(
    neg(
      mixtureDensityNll(
        logits,
        mu,
        sd,
        ys.map((y) => [...y]),
        { reduction: 'none' },
      ),
    ),
  )
}

/**
 * log p(y | row j) for every row j at its own points: rows × points pairs in one `mixtureDensityNll` call, returned
 * as [points][rows].
 */
export function gridLogDensity(
  mix: { weights: number[][]; means: number[][][]; scales: number[][][] },
  ys: readonly (readonly number[])[],
): number[][] {
  const logits: number[][] = []
  const mu: number[][][] = []
  const sd: number[][][] = []
  const target: number[][] = []
  mix.weights.forEach((w, j) => {
    const lw = w.map((v) => Math.log(Math.max(v, 1e-300)))
    for (const y of ys) {
      logits.push(lw)
      mu.push(mix.means[j] ?? [])
      sd.push(mix.scales[j] ?? [])
      target.push([...y])
    }
  })
  const lp = toFlat(neg(mixtureDensityNll(logits, mu, sd, target, { reduction: 'none' })))
  const G = mix.weights.length
  return ys.map((_, i) => Array.from({ length: G }, (_, j) => lp[j * ys.length + i] ?? Number.NaN))
}

/**
 * The modes of one mixture row, most probable first: L-BFGS on −log p(y) from every component mean with a visible
 * weight, the end points merged when closer than a tenth of the smallest scale, each with its density.
 */
export function mixtureModes(row: MixtureRow): { value: number[]; density: number }[] {
  const lw = row.weights.map((w) => Math.log(Math.max(w, 1e-300)))
  const D = row.means[0]?.length ?? 1
  const negLog = (y: Value) =>
    mixtureDensityNll([lw], [row.means.map((m) => [...m])], [row.scales.map((s) => [...s])], reshape(y, [1, D]))
  const tiny = Math.min(...row.scales.flat()) / 10
  const found: { value: number[]; density: number }[] = []
  row.means.forEach((start, k) => {
    if ((row.weights[k] ?? 0) < 1e-3) return
    const r = lbfgs(negLog, [...start], { gradTol: 1e-9, maxIterations: 200 })
    const value = Array.from(toFlat(r.x as Value))
    if (found.some((f) => Math.hypot(...f.value.map((v, d) => v - (value[d] ?? 0))) < tiny)) return
    found.push({ value, density: Math.exp(-r.fun) })
  })
  return found.sort((a, b) => b.density - a.density)
}

// ── The run ──────────────────────────────────────────────────────────────────────────────────────────────────────────

/** Train both networks; yields the share done and returns the run. */
export function* mdnRun(input: MdnRunInput): Generator<number, MdnRun> {
  const data = mdnData(input.data)
  const d = data.x[0]?.length ?? 1
  const D = data.y[0]?.length ?? 1
  const K = input.components
  const n = data.x.length
  // Column means and standard deviations (over n) of the inputs.
  const shift = Array.from({ length: d }, (_, j) => data.x.reduce((a, r) => a + (r[j] ?? 0), 0) / n)
  const scale = shift.map((m, j) => Math.sqrt(data.x.reduce((a, r) => a + ((r[j] ?? 0) - m) ** 2, 0) / n) || 1)
  const x = standardised(data.x, shift, scale)
  const y = tensor(data.y)
  const nets = networks(d, D, K, input.hidden)

  const mixtureLoss = (p: Params): Value => {
    const h = mixtureHead(nets.mixture.apply(p, x), K, D)
    return mixtureDensityNll(h.logits, h.means, h.scales, y)
  }
  const meanLoss = (p: Params): Value => mse(nets.mean.apply(p, x), y)

  const root = keyFromPath(input.seed, 'lab-mdn-run')
  const start = {
    mixture: xavierParams(nets.mixture, foldIn(root, 0)),
    mean: xavierParams(nets.mean, foldIn(root, 1)),
  }

  // Each network as a stepped algorithm whose state gives its flat parameters.
  type Step = { flat: number[]; done: boolean }
  const stepper = (loss: (p: Params) => Value, p0: Params): (() => Step | null) => {
    if (input.method.method === 'lbfgs') {
      const it = iterate(
        lbfgsAlgorithm((p) => loss(p as Params), p0, { memory: input.method.memory }),
        {
          seed: 0,
          maxSteps: input.steps,
        },
      )
      return () => {
        const r = it.next()
        return r.done ? null : { flat: Array.from(r.value.state.x), done: r.value.status !== undefined }
      }
    }
    const optimiser = chain(clipByGlobalNorm(10), adam({ learningRate: input.method.stepSize }))
    const it = iterate(
      minimizer((p) => loss(p as Params), p0, optimiser),
      { seed: 0, maxSteps: input.steps },
    )
    return () => {
      const r = it.next()
      return r.done ? null : { flat: Array.from(ravel(r.value.state.params).flat), done: false }
    }
  }
  const nextMixture = stepper(mixtureLoss, start.mixture)
  const nextMean = stepper(meanLoss, start.mean)

  const history: MdnHistory = { step: [], nll: [], meanNll: [], mse: [], meanMse: [] }
  const checkpoints: MdnCheckpoint[] = []
  const run = { shift, scale }
  const record = (t: number, pm: number[], pe: number[]) => {
    const p = nets.unravelMixture(pm)
    history.step.push(t)
    history.nll.push(item(mixtureLoss(p)))
    const mix = mixtureAt(nets, pm, data.x, run)
    const mdnMean = mixtureMean(mix)
    const net = meanAt(nets, pe, data.x, run)
    const sq = (pred: number[][]) =>
      data.y.reduce((a, r, i) => a + r.reduce((b, v, j) => b + (v - (pred[i]?.[j] ?? 0)) ** 2, 0), 0)
    history.mse.push(sq(mdnMean) / (n * D))
    history.meanMse.push(item(meanLoss(nets.unravelMean(pe))))
    // The squared-error network as a Gaussian with one residual variance per coordinate.
    let ll = 0
    for (let j = 0; j < D; j++) {
      const v = Math.max(1e-12, data.y.reduce((a, r, i) => a + ((r[j] ?? 0) - (net[i]?.[j] ?? 0)) ** 2, 0) / n)
      ll += -0.5 * Math.log(2 * Math.PI * v) - 0.5
    }
    history.meanNll.push(-ll)
  }

  const every = Math.max(1, Math.round(input.steps / 50))
  const recordEvery = Math.max(1, Math.floor(input.steps / 200))
  const a0 = nextMixture()
  const b0 = nextMean()
  if (!a0 || !b0) throw new Error('mdnRun: no start')
  let a: Step = a0
  let b: Step = b0
  record(0, a.flat, b.flat)
  checkpoints.push({ step: 0, mixture: a.flat, mean: b.flat })
  yield 0
  let k = 0
  for (let t = 1; t <= input.steps; t++) {
    const na = a.done ? a : (nextMixture() ?? { ...a, done: true })
    const nb = b.done ? b : (nextMean() ?? { ...b, done: true })
    a = na
    b = nb
    k = t
    const diverged = !Number.isFinite(a.flat[0] ?? 0) || !Number.isFinite(b.flat[0] ?? 0)
    const last = t === input.steps || diverged || (a.done && b.done)
    if (t % recordEvery === 0 || last) record(t, a.flat, b.flat)
    if (t % every === 0 || last) checkpoints.push({ step: t, mixture: a.flat, mean: b.flat })
    if (t % every === 0) yield t / input.steps
    if (last) break
  }
  return { input, steps: k, shift, scale, history, checkpoints }
}
