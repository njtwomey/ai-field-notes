/**
 * The neural ODE showcase's training runs, composed from omai-engine for the page's worker (the figure-specific
 * trainers of gap TR-7). Three tasks share one solver set-up (`odeSolver`: Euler or RK4 at a fixed step, or the adaptive
 * Dormand–Prince RK45), wrapped to count the field's evaluations forward and backward:
 *
 * - `odeRun`: a classifier on 2-d points or a regressor on the reflection g(x) = −x (Dupont et al., 2019), with the
 *   field in omai's `ODEBlock`, `AugmentedODEBlock` or `SecondOrderODEBlock` (gradients through the solver or by
 *   the adjoint), or a ResNet of untied Euler steps; RNODE's kinetic and Jacobian-Frobenius integrals (Finlay et al.,
 *   2020) by an augmented state, and at checkpoints the adjoint gradient against backprop's.
 * - `cnfRun`: a continuous normalising flow (omai's `CNF`, FFJORD), the trace exact or by Hutchinson's estimator.
 * - `latentRun`: a latent ODE (Rubanova et al., 2019), minimal: a `GRUCell` encoder read backwards over irregular
 *   observations, a 2-d latent `ODEBlock` and a `Linear` decoder, trained on the ELBO.
 *
 * Training is Adam on minibatches with the gradient's global norm clipped to 1. Runs are deterministic in their seed,
 * wall times aside, and return plain arrays only, so they cross from the worker as they are.
 */
import { valueAndGrad, vjp } from 'omai-engine/autodiff'
import { generate } from 'omai-engine/data'
import { checkerboard, circles, moons, rings, spirals } from 'omai-engine/datasets'
import { odeSolver } from 'omai-engine/dynamics/ode'
import { crossEntropy, mse } from 'omai-engine/losses'
import { blocks, GRUCell, Linear, mlp, Tanh, type Module, type Params } from 'omai-engine/nn'
import { adam, applyUpdates, chain, clipByGlobalNorm } from 'omai-engine/optim'
import { foldIn, keyFromPath, normal, randint, uniform, type Key } from 'omai-engine/random'
import {
  add,
  concat,
  exp,
  item,
  mean,
  mul,
  neg,
  reshape,
  sign,
  sliceAxis,
  softmax,
  square,
  sub,
  sum,
  take,
  tensor,
  toFlat,
  treeFlatten,
  zeros,
  type Value,
} from 'omai-engine/tensor'
import type { Settings } from './settings'

// ── Shared pieces ─────────────────────────────────────────────────────────────────────────────────────────────────

type Field = (t: number, y: Value) => Value
type Solve = (f: Field, y0: Value, times: readonly number[]) => Value[]

const now = () => performance.now()
const flat = (v: Value): number[] => Array.from(toFlat(v))
const spaced = (a: number, b: number, m: number): number[] =>
  Array.from({ length: m }, (_, i) => (m === 1 ? a : a + ((b - a) * i) / (m - 1)))
const keyOf = (seed: number, ...path: (string | number)[]) => keyFromPath(seed, 'lab', 'neural-ode', ...path)
const withTime = (z: Value, t: number): Value => concat([z, add(zeros([z.shape[0] ?? 1, 1]), t)], -1)

/** Points on a g × g grid over [−box, box]², x inner, y outer. */
function planeGrid(box: number, g: number) {
  const axis = spaced(-box, box, g)
  return { axis, points: tensor(axis.flatMap((y) => axis.map((x) => [x, y]))) }
}

/** The half-width of a square holding every coordinate times `margin`, up to a multiple of 0.5. */
function boxOf(x: readonly number[], margin = 1.25): number {
  let m = 0
  for (const v of x) m = Math.max(m, Math.abs(v))
  return Math.ceil(m * margin * 2) / 2 || 1
}

/** Rows centred per column and scaled by one factor, so the standard deviation over all entries is 1. */
function standardise(x: number[][]): number[][] {
  const d = x[0]?.length ?? 0
  const centre = Array.from({ length: d }, (_, j) => x.reduce((s, r) => s + (r[j] ?? 0), 0) / x.length)
  const c = x.map((r) => r.map((v, j) => v - (centre[j] ?? 0)))
  const sd = Math.sqrt(c.reduce((s, r) => s + r.reduce((q, v) => q + v * v, 0), 0) / (x.length * d)) || 1
  return c.map((r) => r.map((v) => v / sd))
}

/**
 * The settings' solver, counting field evaluations: a solve over negated times is the adjoint's backward solve.
 * `hooks.onBackward` sees each backward solve's times and states (for the reconstruction error).
 */
function countedSolver(s: Settings) {
  const base: Solve =
    s.method === 'dormand-prince'
      ? odeSolver('RK45', { rtol: s.rtol, atol: s.rtol * 1e-2 })
      : odeSolver(s.method === 'euler' ? 'Euler' : 'RK4', { dt: s.stepSize })
  const work = { forward: 0, backward: 0 }
  const hooks: { onBackward: ((times: readonly number[], states: Value[]) => void) | null } = { onBackward: null }
  const solve: Solve = (f, y0, times) => {
    const backward = (times[0] ?? 0) < 0
    const states = base(
      (t, y) => {
        if (backward) work.backward++
        else work.forward++
        return f(t, y)
      },
      y0,
      times,
    )
    if (backward) hooks.onBackward?.(times, states)
    return states
  }
  /** The work since the last take; backprop's backward pass replays the forward evaluations. */
  const takeWork = (gradient: 'backprop' | 'adjoint' | 'none') => {
    const out = {
      forward: work.forward,
      backward: gradient === 'backprop' ? work.forward : gradient === 'adjoint' ? work.backward : 0,
    }
    work.forward = 0
    work.backward = 0
    return out
  }
  return { solve, takeWork, hooks }
}

/** The optimiser of every run: Adam with the gradient's global norm clipped to 1. */
function trainer<P>(rate: number, start: P) {
  const optimizer = chain(clipByGlobalNorm(1), adam({ learningRate: rate }))
  let params = start
  let state = optimizer.init(start)
  return {
    get params() {
      return params
    },
    /** One update on `loss`; returns the loss before it, or NaN (and no update) when it is not finite. */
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

const describe = (e: unknown) => (e instanceof Error ? e.message : String(e))
const meanOf = (v: readonly number[]) => v.reduce((a, b) => a + b, 0) / Math.max(1, v.length)

/** Per-iteration records shared by the runs. */
export interface Trace {
  /** The minibatch loss (with regularisers). */
  readonly loss: number[]
  /** Field evaluations of the forward solves (the depth for a ResNet). */
  readonly nfeForward: number[]
  /** Field evaluations of the backward pass (backprop's replay the forward). */
  readonly nfeBackward: number[]
  readonly wallMs: number[]
}
const emptyTrace = () => ({
  loss: [] as number[],
  nfeForward: [] as number[],
  nfeBackward: [] as number[],
  wallMs: [] as number[],
})

// ── Data ──────────────────────────────────────────────────────────────────────────────────────────────────────────

/**
 * A disc inside a ring (Dupont et al., 2019): n points uniform by area on the disc r ≤ 0.5 (class 0) and on the annulus
 * 1 ≤ r ≤ 1.5 (class 1), split in proportion to their areas.
 */
function discInRing(key: Key, n: number): { x: number[][]; y: number[] } {
  const [r1, r2, r3] = [0.5, 1, 1.5]
  const u = toFlat(uniform(key, [n, 2]))
  const inner = Math.round((n * r1 * r1) / (r1 * r1 + r3 * r3 - r2 * r2))
  const x: number[][] = []
  const y: number[] = []
  for (let i = 0; i < n; i++) {
    const outer = i >= inner
    const [a, b] = outer ? [r2, r3] : [0, r1]
    const r = Math.sqrt(a * a + (u[2 * i] ?? 0) * (b * b - a * a))
    const phi = 2 * Math.PI * (u[2 * i + 1] ?? 0)
    x.push([r * Math.cos(phi), r * Math.sin(phi)])
    y.push(outer ? 1 : 0)
  }
  return { x, y }
}

const pairs = (v: ArrayLike<number>) =>
  Array.from({ length: v.length / 2 }, (_, i) => [v[2 * i] ?? 0, v[2 * i + 1] ?? 0])

/** A labelled 2-d set from omai's generators. */
const labelled = (d: { x: Value; y: Value }) => ({
  x: pairs(toFlat(d.x)),
  y: Array.from(toFlat(d.y), (v) => Math.round(v)),
})

/** The classification data of a setting. */
function classData(s: Settings): { x: number[][]; y: number[] } {
  const key = keyOf(s.seed, 'data', s.classData)
  if (s.classData === 'disc') return discInRing(key, 400)
  if (s.classData === 'circles')
    return labelled(generate(circles, { knobs: { n: 300, noise: 0.04, factor: 0.45 }, key }).data)
  if (s.classData === 'moons')
    return labelled(generate(moons, { knobs: { n: 300, noise: 0.08, spacing: 'random' }, key }).data)
  return labelled(generate(spirals, { knobs: { n: 300, noise: 0.03, arms: 2 }, key }).data)
}

/** The density data of a setting, standardised; the checkerboard keeps one colour of tiles. */
function densityData(s: Settings): number[][] {
  const key = keyOf(s.seed, 'density', s.densityData)
  if (s.densityData === 'moons')
    return standardise(labelled(generate(moons, { knobs: { n: 1000, noise: 0.06, spacing: 'random' }, key }).data).x)
  if (s.densityData === 'rings')
    return standardise(labelled(generate(rings, { knobs: { n: 1200, rings: 3, noise: 0.08 }, key }).data).x)
  const board = labelled(generate(checkerboard, { knobs: { n: 2000, cells: 4 }, key }).data)
  return standardise(board.x.filter((_, i) => board.y[i] === 0))
}

// ── Classification and regression ─────────────────────────────────────────────────────────────────────────────────

/** The adjoint against backprop at a checkpoint, on a fixed batch of 64 points. */
export interface GradientComparison {
  /** |g_adjoint − g_backprop| / |g_backprop| over every parameter. */
  readonly relativeError: number
  /** The largest |ẑ(0) − z(0)|: the start the adjoint's backward solve reconstructs, against the one kept. */
  readonly reconstructionError: number
  readonly backpropEvaluations: number
  readonly adjointForward: number
  readonly adjointBackward: number
  /** Floats held for backprop's backward pass (an estimate): every evaluation's inputs and activations. */
  readonly backpropMemory: number
  /** Floats held for the adjoint's backward pass (an estimate): the checkpointed states and one evaluation. */
  readonly adjointMemory: number
}

export interface OdeCheckpoint {
  readonly step: number
  /** Loss on the whole set (without regularisers). */
  readonly loss: number
  /** Accuracy (classification) or mean squared error (regression) on the whole set. */
  readonly metric: number
  /** States of the shown points at each frame time, [frames × shown × S] row-major. */
  readonly paths: number[]
  /**
   * The field: on the quiver grid [g² × 2] per frame time (one when autonomous) for a 2-d state; for a 1-d state one
   * array of (1, f) pairs over the (t, x) grid, x outer; null for a ResNet, a second-order NODE or a larger state.
   */
  readonly field: number[][] | null
  /** P(class 1) on the decision grid (y outer) for 2-d classification, or the fit on `decisionAxis` for regression. */
  readonly decision: number[] | null
  /** Forward evaluations of one solve of the shown points (0 for a ResNet). */
  readonly evaluations: number
  readonly gradient: GradientComparison | null
}

export interface OdeRun extends Trace {
  readonly task: 'classification' | 'regression'
  readonly kind: Settings['model']
  readonly gradientMethod: 'backprop' | 'adjoint'
  readonly steps: number
  readonly error: string | null
  readonly dim: number
  readonly stateDim: number
  readonly classes: number
  /** The data as trained on, [n × d]. */
  readonly data: number[]
  readonly labels: number[]
  /** Regression targets [n × d] (empty for classification). */
  readonly targets: number[]
  readonly shown: number[]
  readonly times: number[]
  readonly box: number
  readonly fieldAxis: number[]
  readonly fieldTimes: number[]
  readonly decisionAxis: number[]
  readonly checkpoints: OdeCheckpoint[]
}

const FRAMES = 21
const SHOWN = 160
const FIELD_GRID = 11
const DECISION_GRID = 36
const CHECKPOINTS = 16
const BATCH = 128

/** Trains a member of the neural ODE family; yields the share done and returns the run. */
export function* odeRun(s: Settings): Generator<number, OdeRun> {
  const task = s.task === 'regression' ? 'regression' : 'classification'
  const classify = task === 'classification'
  const set = classify
    ? (() => {
        const d = classData(s)
        return { x: standardise(d.x), y: d.y }
      })()
    : (() => {
        const v = spaced(-1, 1, 40)
        return { x: v.map((a) => [a]), y: v.map((a) => -a) }
      })()
  const n = set.x.length
  const dim = set.x[0]?.length ?? 1
  const X = tensor(set.x)
  const labels = classify ? set.y : set.x.map(() => 0)
  const classes = classify ? Math.max(2, ...labels.map((v) => v + 1)) : 0
  const Y = classify ? tensor(labels) : tensor(set.y.map((v) => [v]))
  const kind = s.model
  const pad = kind === 'anode' ? s.augment : 0
  const S = kind === 'sonode' ? 2 * dim : dim + pad
  const tIn = s.timeDependent ? 1 : 0
  const H = s.hidden
  const regularise = kind !== 'resnet' && (s.kinetic > 0 || s.jacobian > 0)
  const gradientMethod = s.gradient
  const counter = countedSolver(s)
  const root = keyOf(s.seed, 'ode', kind)
  const activation = () => new Tanh()

  // The model: the field in an omai ODE block (or the ResNet's blocks) and a linear readout.
  const fieldNet = mlp([S + tIn, H, H, kind === 'sonode' ? dim : S], { activation, key: foldIn(root, 0) })
  const segments = s.gradient === 'adjoint' ? spaced(0, 1, Math.max(1, s.checkpoints) + 1) : [0, 1]
  const blockOf = (gradient: 'backprop' | 'adjoint', times: readonly number[]): blocks.ODEBlock => {
    const options = { solver: counter.solve, times, gradient, timeDependent: s.timeDependent }
    if (kind === 'sonode') return new blocks.SecondOrderODEBlock(fieldNet, options)
    if (kind === 'anode') return new blocks.AugmentedODEBlock(fieldNet, pad, options)
    return new blocks.ODEBlock(fieldNet, options)
  }
  const block = blockOf(gradientMethod, segments)
  const resnet = Array.from({ length: s.depth }, (_, k) =>
    mlp([S + tIn, H, H, S], { activation, key: foldIn(root, 10 + k) }),
  )
  const head: Module | null = classify ? new Linear(S, classes, { key: foldIn(root, 1) }) : null
  type P = { flow: Params; head: Params }
  const start: P = {
    flow: kind === 'resnet' ? { blocks: resnet.map((m) => m.params) } : block.params,
    head: head ? head.params : {},
  }
  const lift = (x: Value): Value => (S === dim ? x : concat([x, zeros([x.shape[0] ?? 1, S - dim])], -1))
  const readout = (p: P, z: Value): Value => (head ? head.apply(p.head, z) : sliceAxis(z, -1, 0, dim))
  const taskLoss = (p: P, z: Value, y: Value): Value =>
    classify ? crossEntropy(readout(p, z), y) : mse(readout(p, z), y)
  /** A ResNet's states: z_{k+1} = z_k + f_k(z_k)/N, with untied weights. */
  const resnetStates = (p: P, z0: Value): Value[] => {
    const ps = (p.flow['blocks'] ?? []) as Params[]
    const out = [z0]
    let z = z0
    resnet.forEach((m, k) => {
      const input = s.timeDependent ? withTime(z, k / s.depth) : z
      z = add(z, mul(m.apply(ps[k] ?? {}, input), 1 / s.depth))
      out.push(z)
    })
    return out
  }
  const endState = (p: P, x: Value, b: blocks.ODEBlock = block): Value =>
    kind === 'resnet' ? (resnetStates(p, lift(x)).at(-1) as Value) : (b.solve(p.flow, lift(x)).at(-1) as Value)
  /**
   * RNODE: the state carries ∫|f|² dt and Hutchinson's ∫|εᵀ ∂f/∂z|² dt (one Rademacher probe per minibatch),
   * integrated with it; the gradient goes through the solver's steps.
   */
  const withRegularisers = (p: P, x: Value, probe: Value) => {
    const field: Field = (t, y) => {
      const z = sliceAxis(y, -1, 0, S)
      const { out, pullback } = vjp((v: Value) => block.vectorField(p.flow, t, v), z)
      return concat([out, sum(square(out), -1, true), sum(square(pullback(probe)), -1, true)], -1)
    }
    const y0 = concat([lift(x), zeros([x.shape[0] ?? 1, 2])], -1)
    const yT = counter.solve(field, y0, [0, 1]).at(-1) as Value
    return {
      z: sliceAxis(yT, -1, 0, S),
      kinetic: mean(sliceAxis(yT, -1, S, S + 1)),
      jacobian: mean(sliceAxis(yT, -1, S + 1, S + 2)),
    }
  }
  const lossOf = (p: P, x: Value, y: Value, key: Key): Value => {
    if (!regularise) return taskLoss(p, endState(p, x), y)
    const r = withRegularisers(p, x, sign(normal(key, [x.shape[0] ?? 1, S])))
    return add(taskLoss(p, r.z, y), add(mul(r.kinetic, s.kinetic), mul(r.jacobian, s.jacobian)))
  }

  // What the figures show.
  const xs = set.x.flat()
  const shown = spaced(0, n - 1, Math.min(SHOWN, n)).map(Math.round)
  const shownX = take(X, shown, 0)
  const times = spaced(0, 1, FRAMES)
  const box = dim === 1 ? Math.max(1.5, boxOf(xs, 1.6)) : boxOf(xs)
  const planeField = S === 2 && kind !== 'resnet' && kind !== 'sonode'
  const timeField = S === 1 && kind !== 'resnet'
  const fieldPlane = planeField ? planeGrid(2 * box, FIELD_GRID) : null
  const fieldTimes = spaced(0, 1, FIELD_GRID)
  const fieldAxis = fieldPlane ? fieldPlane.axis : spaced(-box, box, FIELD_GRID)
  const decisionPlane = classify && dim === 2 ? planeGrid(box, DECISION_GRID) : null
  const curveX = spaced(-box, box, 61)
  const compareIds = spaced(0, n - 1, Math.min(64, n)).map(Math.round)
  const compareX = take(X, compareIds, 0)
  const compareY = take(Y, compareIds, 0)
  const backpropBlock = kind === 'resnet' ? null : blockOf('backprop', [0, 1])
  const adjointBlock = kind === 'resnet' ? null : blockOf('adjoint', segments)

  const flowStates = (p: P, x: Value, at: readonly number[]): Value[] => {
    if (kind === 'resnet') {
      const states = resnetStates(p, lift(x))
      return at.map((t) => states[Math.round(Math.min(1, Math.max(0, t)) * s.depth)] as Value)
    }
    return counter.solve((t, y) => block.vectorField(p.flow, t, y), lift(x), at)
  }
  const evaluateAll = (p: P) => {
    const z = endState(p, X)
    const loss = item(taskLoss(p, z, Y))
    if (!classify) return { loss, metric: loss }
    const prob = toFlat(softmax(readout(p, z)))
    let correct = 0
    for (let i = 0; i < n; i++) {
      let best = 0
      for (let k = 1; k < classes; k++) if ((prob[i * classes + k] ?? 0) > (prob[i * classes + best] ?? 0)) best = k
      if (best === labels[i]) correct++
    }
    return { loss, metric: correct / n }
  }
  const fieldAt = (p: P, t: number): number[] => {
    if (fieldPlane) return flat(block.vectorField(p.flow, t, fieldPlane.points))
    // 1-d state: (1, f(t, x)) on the (t, x) grid, x outer.
    const out = new Array<number>(FIELD_GRID * FIELD_GRID * 2).fill(0)
    for (let i = 0; i < FIELD_GRID; i++) {
      const f = toFlat(block.vectorField(p.flow, fieldTimes[i] ?? 0, tensor(fieldAxis.map((v) => [v]))))
      for (let j = 0; j < FIELD_GRID; j++) {
        out[2 * (j * FIELD_GRID + i)] = 1
        out[2 * (j * FIELD_GRID + i) + 1] = f[j] ?? 0
      }
    }
    return out
  }
  const activationWidth = S + 2 * H + tIn
  const compare = (p: P): GradientComparison | null => {
    if (!backpropBlock || !adjointBlock) return null
    const gradOf = (b: blocks.ODEBlock) =>
      treeFlatten(valueAndGrad((q: P) => taskLoss(q, endState(q, compareX, b), compareY))(p).grad).leaves.flatMap(
        (leaf) => flat(leaf),
      )
    counter.takeWork('none')
    const gb = gradOf(backpropBlock)
    const bp = counter.takeWork('none').forward
    const startFlat = flat(lift(compareX))
    let reconstruction = 0
    counter.hooks.onBackward = (ts, states) => {
      // The backward solve of the first segment ends at −t₀ = 0: the reconstructed start.
      if (ts[ts.length - 1] !== 0) return
      const z = toFlat(states.at(-1) as Value)
      for (let k = 0; k < startFlat.length; k++)
        reconstruction = Math.max(reconstruction, Math.abs((z[k] ?? 0) - (startFlat[k] ?? 0)))
    }
    const ga = gradOf(adjointBlock)
    counter.hooks.onBackward = null
    const work = counter.takeWork('adjoint')
    let num = 0
    let den = 0
    gb.forEach((b, k) => {
      num += ((ga[k] ?? 0) - b) ** 2
      den += b * b
    })
    const batch = compareIds.length
    return {
      relativeError: Math.sqrt(num / (den || 1)),
      reconstructionError: reconstruction,
      backpropEvaluations: bp,
      adjointForward: work.forward,
      adjointBackward: work.backward,
      backpropMemory: bp * batch * activationWidth,
      adjointMemory: segments.length * batch * S + batch * activationWidth,
    }
  }
  const checkpoint = (step: number, p: P): OdeCheckpoint => {
    counter.takeWork('none')
    const all = evaluateAll(p)
    counter.takeWork('none')
    const states = flowStates(p, shownX, times)
    const evaluations = counter.takeWork('none').forward
    const paths = states.flatMap((v) => flat(v))
    const field =
      planeField || timeField
        ? s.timeDependent && planeField
          ? times.map((t) => fieldAt(p, t))
          : [fieldAt(p, 0)]
        : null
    let decision: number[] | null = null
    if (decisionPlane) {
      const prob = toFlat(softmax(readout(p, endState(p, decisionPlane.points))))
      decision = Array.from({ length: DECISION_GRID * DECISION_GRID }, (_, i) => prob[i * classes + 1] ?? 0)
    } else if (!classify) {
      decision = flat(readout(p, endState(p, tensor(curveX.map((v) => [v])))))
    }
    const gradient = compare(p)
    counter.takeWork('none')
    return { step, loss: all.loss, metric: all.metric, paths, field, decision, evaluations, gradient }
  }

  const trace = emptyTrace()
  const checkpoints: OdeCheckpoint[] = []
  const every = Math.max(1, Math.round(s.steps / CHECKPOINTS))
  const train = trainer(s.learningRate, start)
  const batch = Math.min(BATCH, n)
  let error: string | null = null
  try {
    checkpoints.push(checkpoint(0, train.params))
    for (let t = 1; t <= s.steps; t++) {
      const ids = randint(keyOf(s.seed, 'batch', t), [batch], 0, n)
      const xb = take(X, ids, 0)
      const yb = take(Y, ids, 0)
      counter.takeWork('none')
      const began = now()
      const v = train.step((p) => lossOf(p, xb, yb, keyOf(s.seed, 'probe', t)))
      const ms = now() - began
      const work = counter.takeWork(kind === 'resnet' ? 'none' : gradientMethod)
      if (!Number.isFinite(v)) {
        error = `the loss is not finite at iteration ${t}`
        break
      }
      trace.loss.push(v)
      trace.nfeForward.push(kind === 'resnet' ? s.depth : work.forward)
      trace.nfeBackward.push(kind === 'resnet' ? s.depth : work.backward)
      trace.wallMs.push(ms)
      if (t % every === 0 || t === s.steps) checkpoints.push(checkpoint(t, train.params))
      yield t / s.steps
    }
  } catch (e) {
    error = describe(e)
  }
  return {
    task,
    kind,
    gradientMethod,
    steps: s.steps,
    error,
    dim,
    stateDim: S,
    classes,
    data: xs,
    labels,
    targets: classify ? [] : set.y,
    shown,
    times,
    box,
    fieldAxis,
    fieldTimes,
    decisionAxis: decisionPlane ? decisionPlane.axis : curveX,
    checkpoints,
    ...trace,
  }
}

// ── Continuous normalising flow ───────────────────────────────────────────────────────────────────────────────────

export interface CnfCheckpoint {
  readonly step: number
  /** NLL per point on up to 512 data points, exact trace. */
  readonly nll: number
  /** On 128 points: the exact NLL, and Hutchinson's estimate over six probes (mean and sd). */
  readonly hutchinson: { readonly mean: number; readonly sd: number; readonly exact: number }
  /** Base samples carried to the data, [frames × samples × 2]. */
  readonly samples: number[]
  /** log pₛ on the density grid per frame (y outer). */
  readonly density: number[][]
  /** The flow's field in display time on the quiver grid per frame. */
  readonly field: number[][]
  /** Evaluations of carrying the samples. */
  readonly evaluations: number
}

export interface CnfRun extends Trace {
  readonly steps: number
  readonly error: string | null
  readonly estimator: Settings['estimator']
  readonly data: number[]
  readonly box: number
  /** Display times s on [0, 1]: s = 0 the base N(0, I), s = 1 the data (omai's CNF time is 1 − s). */
  readonly times: number[]
  readonly gridAxis: number[]
  readonly fieldAxis: number[]
  readonly checkpoints: CnfCheckpoint[]
}

const CNF_FRAMES = 11
const CNF_SAMPLES = 600
const CNF_GRID = 24
const CNF_CHECKPOINTS = 8
/** Points whose NLL a checkpoint reports, evenly spaced through the data. */
const CNF_NLL_POINTS = 512
const LOG_2PI = Math.log(2 * Math.PI)

/** Trains a CNF by maximum likelihood; yields the share done and returns the run. */
export function* cnfRun(s: Settings): Generator<number, CnfRun> {
  const set = densityData(s)
  const n = set.length
  const X = tensor(set)
  const counter = countedSolver(s)
  const make = (trace: 'exact' | 'hutchinson') =>
    new blocks.CNF(2, {
      solver: counter.solve,
      hidden: [s.hidden, s.hidden],
      trace,
      noise: s.probe,
      key: keyOf(s.seed, 'cnf', 'init'),
    })
  const model = make(s.estimator)
  const exact = make('exact')
  const hutchinson = make('hutchinson')
  const xs = set.flat()
  const box = Math.max(boxOf(xs, 1.15), 3)
  const times = spaced(0, 1, CNF_FRAMES)
  const grid = planeGrid(box, CNF_GRID)
  const quiver = planeGrid(box, FIELD_GRID)
  const base = normal(keyOf(s.seed, 'cnf', 'samples'), [CNF_SAMPLES, 2])
  const evalIds = spaced(0, n - 1, Math.min(128, n)).map(Math.round)
  const evalBatch = take(X, evalIds, 0)
  const nllSet = take(X, spaced(0, n - 1, Math.min(CNF_NLL_POINTS, n)).map(Math.round), 0)
  const baseLog = (z: Value) => sub(mul(sum(square(z), -1), -0.5), LOG_2PI)

  /** log p at CNF time τ: carry x to the base over [τ, 1] with the exact trace. */
  const logDensityAt = (p: Params, x: Value, tau: number): Value => {
    if (tau >= 1) return baseLog(x)
    const field: Field = (t, y) => {
      const z = sliceAxis(y, -1, 0, 2)
      return concat([exact.vectorField(p, t, z), exact.jacobianTrace(p, t, z)], -1)
    }
    const yT = counter.solve(field, concat([x, zeros([x.shape[0] ?? 1, 1])], -1), [tau, 1]).at(-1) as Value
    return add(baseLog(sliceAxis(yT, -1, 0, 2)), reshape(sliceAxis(yT, -1, 2, 3), [-1]))
  }
  const nllOf = (v: Value) => -item(mean(v))
  const checkpoint = (step: number, p: Params): CnfCheckpoint => {
    counter.takeWork('none')
    const nll = nllOf(exact.logProb(p, nllSet))
    const exactNll = nllOf(exact.logProb(p, evalBatch))
    const estimates = Array.from({ length: 6 }, (_, k) =>
      nllOf(hutchinson.logProb(p, evalBatch, { key: keyOf(s.seed, 'cnf', 'hutchinson', step, k) })),
    )
    const m = meanOf(estimates)
    const sd = Math.sqrt(estimates.reduce((a, b) => a + (b - m) ** 2, 0) / (estimates.length - 1))
    counter.takeWork('none')
    // Display time s runs from the base (CNF time 1) to the data (CNF time 0): dx/ds = −f(x, 1 − s).
    const carried = counter.solve((t, y) => mul(exact.vectorField(p, 1 - t, y), -1), base, times)
    const evaluations = counter.takeWork('none').forward
    const density = times.map((t) => flat(logDensityAt(p, grid.points, 1 - t)))
    const field = times.map((t) => flat(mul(exact.vectorField(p, 1 - t, quiver.points), -1)))
    counter.takeWork('none')
    return {
      step,
      nll,
      hutchinson: { mean: m, sd, exact: exactNll },
      samples: carried.flatMap((v) => flat(v)),
      density,
      field,
      evaluations,
    }
  }

  const trace = emptyTrace()
  const checkpoints: CnfCheckpoint[] = []
  const every = Math.max(1, Math.round(s.steps / CNF_CHECKPOINTS))
  const train = trainer(s.learningRate, model.params)
  const batch = Math.min(BATCH, n)
  let error: string | null = null
  try {
    checkpoints.push(checkpoint(0, train.params))
    for (let t = 1; t <= s.steps; t++) {
      const xb = take(X, randint(keyOf(s.seed, 'batch', t), [batch], 0, n), 0)
      const key = keyOf(s.seed, 'probe', t)
      counter.takeWork('none')
      const began = now()
      const v = train.step((p) => neg(mean(model.logProb(p, xb, { key }))))
      const ms = now() - began
      const work = counter.takeWork('backprop')
      if (!Number.isFinite(v)) {
        error = `the loss is not finite at iteration ${t}`
        break
      }
      trace.loss.push(v)
      trace.nfeForward.push(work.forward)
      trace.nfeBackward.push(work.backward)
      trace.wallMs.push(ms)
      if (t % every === 0 || t === s.steps) checkpoints.push(checkpoint(t, train.params))
      yield t / s.steps
    }
  } catch (e) {
    error = describe(e)
  }
  return {
    steps: s.steps,
    error,
    estimator: s.estimator,
    data: xs,
    box,
    times,
    gridAxis: grid.axis,
    fieldAxis: quiver.axis,
    checkpoints,
    ...trace,
  }
}

// ── Latent ODE ────────────────────────────────────────────────────────────────────────────────────────────────────

/**
 * Trajectories on a grid of 40 times over [0, 4]: sines (1-d) of random amplitude, frequency and phase, or decaying
 * spirals (2-d, Chen et al., 2018) turning either way. Each is observed, with noise sd 0.05, at a random ~40% of the
 * grid times in the first half (the first time kept when nothing else is), the window the model reads.
 */
function trajectories(key: Key, kind: 'sine' | 'spiral', n = 96, grid = 40, duration = 4) {
  const d = kind === 'sine' ? 1 : 2
  const times = spaced(0, duration, grid)
  const window = Math.floor(grid / 2)
  const u = toFlat(uniform(foldIn(key, 0), [n * 4]))
  const eps = toFlat(normal(foldIn(key, 1), [n * grid * d]))
  const keep = toFlat(uniform(foldIn(key, 2), [n * grid]))
  const truth = new Array<number>(n * grid * d).fill(0)
  const mask = new Array<number>(n * grid).fill(0)
  for (let i = 0; i < n; i++) {
    const [a, b, c, e] = [u[4 * i] ?? 0, u[4 * i + 1] ?? 0, u[4 * i + 2] ?? 0, u[4 * i + 3] ?? 0]
    for (let j = 0; j < grid; j++) {
      const t = times[j] ?? 0
      if (kind === 'sine') truth[i * grid + j] = (0.5 + a) * Math.sin((1.5 + 1.5 * b) * t + 2 * Math.PI * c)
      else {
        const dir = e < 0.5 ? 1 : -1
        const r = (0.8 + 0.6 * a) * Math.exp(-0.25 * t)
        const phi = dir * (1.2 + 0.6 * b) * t + 2 * Math.PI * c
        truth[(i * grid + j) * 2] = r * Math.cos(phi)
        truth[(i * grid + j) * 2 + 1] = r * Math.sin(phi)
      }
    }
    let count = 0
    for (let j = 0; j < window; j++) {
      const on = (keep[i * grid + j] ?? 1) < 0.4 || (j === 0 && count === 0)
      mask[i * grid + j] = on ? 1 : 0
      if (on) count++
    }
  }
  const x = truth.map((v, k) => v + 0.05 * (eps[k] ?? 0))
  return { d, times, window, x, truth, mask }
}

export interface LatentCheckpoint {
  readonly step: number
  readonly interpolation: number
  readonly extrapolation: number
  /** Decoded paths at z₀ = μ of the shown trajectories, [shown × T × D]. */
  readonly predictions: number[]
  /** Their latent paths, [T × shown × L]. */
  readonly latents: number[]
  /** The latent field on the quiver grid [g² × 2]. */
  readonly field: number[]
}

export interface LatentRun extends Trace {
  readonly kind: 'sine' | 'spiral'
  readonly steps: number
  readonly error: string | null
  readonly dim: number
  readonly latent: number
  readonly times: number[]
  readonly observedUntil: number
  /** The shown trajectories' observations and truth [shown × T × D], and mask [shown × T]. */
  readonly observations: number[]
  readonly truth: number[]
  readonly mask: number[]
  readonly fieldAxis: number[]
  readonly checkpoints: LatentCheckpoint[]
}

const SHOWN_PATHS = 4

/** Trains a latent ODE on the ELBO of the observed points; yields the share done and returns the run. */
export function* latentRun(s: Settings): Generator<number, LatentRun> {
  const set = trajectories(keyOf(s.seed, 'latent', 'data', s.latentData), s.latentData)
  const { d: D, times, window } = set
  const T = times.length
  const n = set.mask.length / T
  const L = 2
  const E = 16
  const H = 24
  const sigma = 0.1
  const root = keyOf(s.seed, 'latent', 'init')
  const counter = countedSolver(s)
  // Time-major tensors: x [T, n, D] and mask [T, n, 1].
  const X = tensor(
    times.map((_, j) => Array.from({ length: n }, (_, i) => set.x.slice((i * T + j) * D, (i * T + j + 1) * D))),
  )
  const M = tensor(times.map((_, j) => Array.from({ length: n }, (_, i) => [set.mask[i * T + j] ?? 0])))
  const cell = new GRUCell(D + 1, E, { key: foldIn(root, 0) })
  const head = new Linear(E, 2 * L, { key: foldIn(root, 1) })
  const fieldNet = mlp([L, H, H, L], { activation: () => new Tanh(), key: foldIn(root, 2) })
  const decoder = new Linear(L, D, { key: foldIn(root, 3) })
  const block = new blocks.ODEBlock(fieldNet, {
    solver: counter.solve,
    times: times.slice(0, window),
    gradient: s.gradient,
    trajectory: true,
  })
  const whole = new blocks.ODEBlock(fieldNet, { solver: counter.solve, times, trajectory: true })
  type P = { cell: Params; head: Params; flow: Params; decoder: Params }
  const start: P = { cell: cell.params, head: head.params, flow: block.params, decoder: decoder.params }
  /** q(z₀): the GRU reads the observed points backwards; unobserved times leave its state unchanged. */
  const encode = (p: P, x: Value, m: Value) => {
    const b = x.shape[1] ?? 1
    let h: Value = zeros([b, E])
    for (let j = window - 1; j >= 0; j--) {
      const xj = reshape(sliceAxis(x, 0, j, j + 1), [b, D])
      const mj = reshape(sliceAxis(m, 0, j, j + 1), [b, 1])
      const next = cell.apply(p.cell, { input: concat([mul(xj, mj), mj], -1), h })
      h = add(mul(mj, next), mul(sub(1, mj), h))
    }
    const out = head.apply(p.head, h)
    return { mu: sliceAxis(out, -1, 0, L), logVariance: sliceAxis(out, -1, L, 2 * L) }
  }
  const lossOf = (p: P, x: Value, m: Value, key: Key): Value => {
    const b = x.shape[1] ?? 1
    const q = encode(p, x, m)
    const z0 = add(q.mu, mul(exp(mul(q.logVariance, 0.5)), normal(key, [b, L])))
    const pred = decoder.apply(p.decoder, block.apply(p.flow, z0)) // [window, b, D]
    const observed = sliceAxis(x, 0, 0, window)
    const mw = sliceAxis(m, 0, 0, window)
    const count = Math.max(
      1,
      toFlat(mw).reduce((a, v) => a + v, 0),
    )
    const recon = mul(sum(mul(mw, square(sub(pred, observed)))), 1 / (2 * sigma * sigma * count))
    const kl = mul(sum(sub(add(square(q.mu), exp(q.logVariance)), add(q.logVariance, 1))), 0.5 / count)
    return add(recon, kl)
  }
  const shownIds = Array.from({ length: Math.min(SHOWN_PATHS, n) }, (_, i) => i)
  const quiver = planeGrid(2.5, FIELD_GRID)
  const checkpoint = (step: number, p: P): LatentCheckpoint => {
    counter.takeWork('none')
    const q = encode(p, X, M)
    const z = whole.apply(p.flow, q.mu) // [T, n, L]
    const pred = toFlat(decoder.apply(p.decoder, z)) // [T, n, D]
    let si = 0
    let se = 0
    for (let j = 0; j < T; j++)
      for (let i = 0; i < n; i++)
        for (let k = 0; k < D; k++) {
          const e = ((pred[(j * n + i) * D + k] ?? 0) - (set.truth[(i * T + j) * D + k] ?? 0)) ** 2
          if (j < window) si += e
          else se += e
        }
    const zs = toFlat(z)
    const predictions: number[] = []
    for (const i of shownIds)
      for (let j = 0; j < T; j++) for (let k = 0; k < D; k++) predictions.push(pred[(j * n + i) * D + k] ?? 0)
    const latents: number[] = []
    for (let j = 0; j < T; j++)
      for (const i of shownIds) for (let k = 0; k < L; k++) latents.push(zs[(j * n + i) * L + k] ?? 0)
    const field = flat(fieldNet.apply((p.flow['field'] ?? {}) as Params, quiver.points))
    counter.takeWork('none')
    return {
      step,
      interpolation: si / (n * window * D),
      extrapolation: se / (n * (T - window) * D),
      predictions,
      latents,
      field,
    }
  }
  const trace = emptyTrace()
  const checkpoints: LatentCheckpoint[] = []
  const every = Math.max(1, Math.round(s.steps / 12))
  const train = trainer(s.learningRate, start)
  const batch = Math.min(32, n)
  let error: string | null = null
  try {
    checkpoints.push(checkpoint(0, train.params))
    for (let t = 1; t <= s.steps; t++) {
      const ids = randint(keyOf(s.seed, 'batch', t), [batch], 0, n)
      const xb = take(X, ids, 1)
      const mb = take(M, ids, 1)
      counter.takeWork('none')
      const began = now()
      const v = train.step((p) => lossOf(p, xb, mb, keyOf(s.seed, 'z0', t)))
      const ms = now() - began
      const work = counter.takeWork(s.gradient)
      if (!Number.isFinite(v)) {
        error = `the loss is not finite at iteration ${t}`
        break
      }
      trace.loss.push(v)
      trace.nfeForward.push(work.forward)
      trace.nfeBackward.push(work.backward)
      trace.wallMs.push(ms)
      if (t % every === 0 || t === s.steps) checkpoints.push(checkpoint(t, train.params))
      yield t / s.steps
    }
  } catch (e) {
    error = describe(e)
  }
  const pick = (v: readonly number[], per: number) => v.slice(0, shownIds.length * per)
  return {
    kind: s.latentData,
    steps: s.steps,
    error,
    dim: D,
    latent: L,
    times,
    observedUntil: window,
    observations: pick(set.x, T * D),
    truth: pick(set.truth, T * D),
    mask: pick(set.mask, T),
    fieldAxis: quiver.axis,
    checkpoints,
    ...trace,
  }
}

// ── The showcase's run ────────────────────────────────────────────────────────────────────────────────────────────

export type Result =
  | { readonly task: 'classification' | 'regression'; readonly run: OdeRun }
  | { readonly task: 'density'; readonly run: CnfRun }
  | { readonly task: 'latent'; readonly run: LatentRun }

/** The run of a setting, by its task. */
export function* showcaseRun(s: Settings): Generator<number, Result> {
  if (s.task === 'density') return { task: 'density', run: yield* cnfRun(s) }
  if (s.task === 'latent') return { task: 'latent', run: yield* latentRun(s) }
  const run = yield* odeRun(s)
  return { task: run.task, run }
}
