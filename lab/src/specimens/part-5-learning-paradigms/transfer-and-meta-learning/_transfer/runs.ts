/**
 * The transfer page's training runs, composed from omai-engine: small MLPs (`linear` with He-uniform init),
 * gradients by `valueAndGrad` (second order through the inner step for MAML), Adam after clipping to a global norm
 * of 10 (`chain`, `clipByGlobalNorm`, `adam`), cross-entropy losses, and the alignment penalties of domain
 * adaptation (MMD, CORAL, and the gradient-reversal layer of DANN written with `stopGradient`). Three runs:
 * domain adaptation on shifted moons, continual learning on rotating tasks (naive, EWC, replay) and MAML on
 * sinusoids against a pretrained baseline. Each is a generator yielding its share done, run in the page's worker.
 */
import { stopGradient, valueAndGrad } from 'omai-engine/autodiff'
import { generate } from 'omai-engine/data'
import { moons } from 'omai-engine/datasets'
import { binaryCrossEntropyWithLogits, crossEntropy } from 'omai-engine/losses'
import { kaimingUniform, linear, relu, zerosInit } from 'omai-engine/nn'
import { adam, applyUpdates, chain, clipByGlobalNorm, type GradientTransformation } from 'omai-engine/optim'
import { keyFromPath, normal, permutation, randint, uniform } from 'omai-engine/random'
import {
  add,
  concat,
  div,
  exp,
  matmul,
  mean,
  mul,
  softmax,
  square,
  sub,
  sum,
  tanh,
  tensor,
  toArray,
  toFlat,
  transpose,
  type Value,
} from 'omai-engine/tensor'

type Rows = number[][]
type Layer = { w: Value; b: Value }
type Net = Layer[]
type ParamTree = Parameters<GradientTransformation['init']>[0]

const keyOf = (...path: (string | number)[]) => keyFromPath(0, 'lab/transfer', ...path)
const flat = (v: Value) => Float64Array.from(toFlat(v))
const scalar = (v: Value) => toFlat(v)[0]

/** An MLP's layers [in → … → out], each `linear` with He-uniform weights and zero biases. */
function initNet(widths: readonly number[], ...path: (string | number)[]): Net {
  return widths.slice(1).map((out, i) => {
    const inp = widths[i]
    return {
      w: kaimingUniform(keyOf(...path, i), [out, inp]),
      b: zerosInit([out]),
    }
  })
}

function applyNet(net: Net, x: Value, act: (v: Value) => Value): Value {
  let h = x
  net.forEach((l, i) => {
    h = linear(h, l.w, l.b)
    if (i < net.length - 1) h = act(h)
  })
  return h
}

/** Adam after clipping to a global norm of 10, its state kept in the closure. */
function trainer<P>(learningRate: number, init: P) {
  const opt = chain(clipByGlobalNorm(10), adam({ learningRate }))
  let state = opt.init(init as unknown as ParamTree)
  return (params: P, loss: (p: P) => Value): { params: P; loss: number } => {
    const { value, grad } = valueAndGrad(loss)(params)
    const u = opt.update(grad as unknown as ParamTree, state, params as unknown as ParamTree)
    state = u.state
    return { params: applyUpdates(params as unknown as ParamTree, u.updates) as unknown as P, loss: scalar(value) }
  }
}

const rowsAt = (x: Rows, ids: ArrayLike<number>) => Array.from(ids, (i) => x[i])
const gridAxis = (grid: number, box: number) =>
  Float64Array.from({ length: grid }, (_, i) => -box + (2 * box * i) / (grid - 1))
/** Grid points row-major in (y, x). */
const gridRows = (gx: Float64Array): Rows =>
  Array.from({ length: gx.length ** 2 }, (_, k) => [gx[k % gx.length], gx[Math.floor(k / gx.length)]])
const argmax2 = (p: Float64Array, i: number) => (p[2 * i + 1] > p[2 * i] ? 1 : 0)

// ── Domain adaptation ─────────────────────────────────────────────────────────────────────────────────────────────

export type Shift = 'rotation' | 'translation' | 'scale'
export type AdaptationMethod = 'source-only' | 'mmd' | 'coral' | 'dann'

/**
 * Two moons (omai's generator, centred, noise 0.1) in a source domain and an independent draw rotated by `amount`
 * radians, translated by `amount` along the diagonal or scaled by 1 + `amount` in the target domain.
 */
export function shiftedMoons(seed: number, shift: Shift, amount: number, n = 400) {
  const draw = (part: string) => {
    const d = generate(moons, { knobs: { n, noise: 0.1 }, key: keyOf('moons', seed, part) }).data
    const x = (toArray(d.x) as Rows).map(([a, b]) => [a - 0.5, b - 0.25])
    return { x, y: Array.from(toFlat(d.y), Number) }
  }
  const source = draw('source')
  const target = draw('target')
  const map = ([x, y]: number[]) =>
    shift === 'rotation'
      ? [Math.cos(amount) * x - Math.sin(amount) * y, Math.sin(amount) * x + Math.cos(amount) * y]
      : shift === 'translation'
        ? [x + amount / Math.SQRT2, y + amount / Math.SQRT2]
        : [(1 + amount) * x, (1 + amount) * y]
  return { source, target: { x: target.x.map(map), y: target.y } }
}

function squaredDistances(a: Value, b: Value): Value {
  const aa = sum(square(a), 1, true)
  const bb = transpose(sum(square(b), 1, true))
  return add(sub(aa, mul(2, matmul(a, transpose(b)))), bb)
}

/** The biased squared MMD with a Gaussian kernel of bandwidth h (Gretton et al. 2012). */
function mmdSquared(xs: Value, xt: Value, h = 1): Value {
  const k = (a: Value, b: Value) => mean(exp(div(squaredDistances(a, b), -2 * h * h)))
  return sub(add(k(xs, xs), k(xt, xt)), mul(2, k(xs, xt)))
}

function covariance(x: Value, n: number): Value {
  const c = sub(x, mean(x, 0, true))
  return div(matmul(transpose(c), c), n - 1)
}

/** CORAL: ‖C_s − C_t‖²_F / (4d²) between the two samples' covariances. */
const coralLoss = (xs: Value, xt: Value, ns: number, nt: number, d: number) =>
  div(sum(square(sub(covariance(xs, ns), covariance(xt, nt)))), 4 * d * d)

/** The gradient-reversal layer: x going forward, −λ times the incoming gradient going back. */
const gradientReversal = (x: Value, lambda: number) => sub(stopGradient(mul(1 + lambda, x)), mul(lambda, x))

export type AdaptationCheckpoint = {
  step: number
  sourceAccuracy: number
  targetAccuracy: number
  /** P(class 1) on the grid, row-major in (y, x). */
  field: Float64Array
  sourceFeatures: Float64Array
  targetFeatures: Float64Array
}

export type AdaptationRun = {
  steps: number
  gridX: Float64Array
  history: { step: number[]; targetAccuracy: number[] }
  checkpoints: AdaptationCheckpoint[]
  source: { x: Rows; y: number[] }
  target: { x: Rows; y: number[] }
}

/**
 * A 2 → 32 → 32 → 2 tanh feature extractor, a linear head and, for DANN, a 2 → 32 → 1 ReLU discriminator behind the
 * gradient-reversal layer, trained together by Adam (step 3e-3) on 64 rows of each domain per step: cross-entropy on
 * the source plus λ times the alignment (MMD with bandwidth 1, CORAL, or the discriminator's cross-entropy). The
 * target labels only score the run. About 30 checkpoints and 150 recorded accuracies.
 */
export function* domainAdaptationRun(o: {
  shift: Shift
  amount: number
  seed: number
  method: AdaptationMethod
  lambda: number
  steps: number
}): Generator<number, AdaptationRun> {
  const { source, target } = shiftedMoons(o.seed, o.shift, o.amount)
  const ns = source.x.length
  const nt = target.x.length
  const batch = 64
  const net = {
    feature: initNet([2, 32, 32, 2], o.seed, 'feature'),
    head: initNet([2, 2], o.seed, 'head'),
    discriminator: initNet([2, 32, 1], o.seed, 'discriminator'),
  }
  type P = typeof net
  const features = (p: P, x: Rows | Value) => applyNet(p.feature, x as Value, tanh)
  const logits = (p: P, x: Rows | Value) => applyNet(p.head, features(p, x), tanh)
  const step = trainer<P>(3e-3, net)
  const gx = gridAxis(40, 2.5)
  const grid = gridRows(gx)
  const probs = (p: P, x: Rows) => flat(softmax(logits(p, x), -1))
  const accuracy = (p: P, x: Rows, y: number[]) => {
    const pr = probs(p, x)
    return y.reduce((a, c, i) => a + (argmax2(pr, i) === c ? 1 : 0), 0) / y.length
  }
  const checkpoint = (t: number, p: P): AdaptationCheckpoint => {
    const pr = probs(p, grid)
    return {
      step: t,
      sourceAccuracy: accuracy(p, source.x, source.y),
      targetAccuracy: accuracy(p, target.x, target.y),
      field: Float64Array.from({ length: grid.length }, (_, i) => pr[2 * i + 1]),
      sourceFeatures: flat(features(p, source.x)),
      targetFeatures: flat(features(p, target.x)),
    }
  }
  const history = { step: [0], targetAccuracy: [accuracy(net, target.x, target.y)] }
  const checkpoints = [checkpoint(0, net)]
  const every = Math.max(1, Math.round(o.steps / 30))
  const recordEvery = Math.max(1, Math.floor(o.steps / 150))
  const domain = tensor(Array.from({ length: 2 * batch }, (_, i) => [i < batch ? 0 : 1]))
  let params = net
  for (let t = 1; t <= o.steps; t++) {
    const si = toFlat(randint(keyOf('da', o.seed, 'source', t), [batch], 0, ns))
    const ti = toFlat(randint(keyOf('da', o.seed, 'target', t), [batch], 0, nt))
    const xs = tensor(rowsAt(source.x, si))
    const ysb = tensor(Array.from(si, (i) => source.y[i]))
    const xt = tensor(rowsAt(target.x, ti))
    params = step(params, (p) => {
      const fs = features(p, xs)
      const ft = features(p, xt)
      const classification = crossEntropy(applyNet(p.head, fs, tanh), ysb)
      if (o.method === 'source-only') return classification
      const alignment =
        o.method === 'mmd'
          ? mmdSquared(fs, ft, 1)
          : o.method === 'coral'
            ? coralLoss(fs, ft, batch, batch, 2)
            : binaryCrossEntropyWithLogits(
                applyNet(p.discriminator, gradientReversal(concat([fs, ft], 0), 1), relu),
                domain,
              )
      return add(classification, mul(o.lambda, alignment))
    }).params
    if (t % recordEvery === 0 || t === o.steps) {
      history.step.push(t)
      history.targetAccuracy.push(accuracy(params, target.x, target.y))
    }
    if (t % every === 0 || t === o.steps) checkpoints.push(checkpoint(t, params))
    if (t % 25 === 0) yield t / o.steps
  }
  return { steps: o.steps, gridX: gx, history, checkpoints, source, target }
}

// ── Continual learning ────────────────────────────────────────────────────────────────────────────────────────────

export type ContinualMethod = 'naive' | 'ewc' | 'replay'

/**
 * Binary tasks of 300 points: in task t the classes sit at ±0.75 along an axis turned by t · 90°, with noise 0.4,
 * around a centre on a circle of radius 2.5 (each task in its own region, so all can be solved at once).
 */
export function rotatingTasks(seed: number, tasks: number, n = 300): { x: Rows; y: number[] }[] {
  return Array.from({ length: tasks }, (_, t) => {
    const a = (t * Math.PI) / 2
    const e = toFlat(normal(keyOf('tasks', seed, t), [n, 2]))
    const cx = tasks > 1 ? 2.5 * Math.cos((2 * Math.PI * t) / tasks) : 0
    const cy = tasks > 1 ? 2.5 * Math.sin((2 * Math.PI * t) / tasks) : 0
    const x: Rows = []
    const y: number[] = []
    for (let i = 0; i < n; i++) {
      const c = i % 2
      const m = (c === 0 ? -1 : 1) * 0.75
      x.push([cx + m * Math.cos(a) + 0.4 * e[2 * i], cy + m * Math.sin(a) + 0.4 * e[2 * i + 1]])
      y.push(c)
    }
    return { x, y }
  })
}

export type ContinualRun = {
  tasks: number
  /** Accuracy on each task (rows) at each recorded step. */
  accuracy: number[][]
  steps: number[]
  /** P(class 1) on the grid after each task. */
  fields: Float64Array[]
  gridX: Float64Array
}

/**
 * One 2 → 32 → 32 → 2 tanh network trained on the tasks in turn (400 Adam steps of size 1e-2 per task, batches of
 * 32): naive fine-tuning; EWC, adding (λ/2) Σ F (θ − θ*)² for each earlier task with F the empirical Fisher diagonal
 * from 100 of its examples; or replay, appending 20 stored examples of each earlier task to every batch.
 */
export function* continualRun(o: {
  tasks: number
  method: ContinualMethod
  lambda: number
  memory: number
  seed: number
}): Generator<number, ContinualRun> {
  const tasks = rotatingTasks(o.seed, o.tasks)
  const stepsPerTask = 400
  let params = initNet([2, 32, 32, 2], o.seed, 'continual')
  const step = trainer<Net>(1e-2, params)
  const logits = (p: Net, x: Rows | Value) => applyNet(p, x as Value, tanh)
  const accuracyOn = (p: Net, k: number) => {
    const pr = flat(softmax(logits(p, tasks[k].x), -1))
    return tasks[k].y.reduce((a, c, i) => a + (argmax2(pr, i) === c ? 1 : 0), 0) / tasks[k].y.length
  }
  const gx = gridAxis(30, 4)
  const grid = gridRows(gx)
  const run: ContinualRun = { tasks: o.tasks, accuracy: tasks.map(() => []), steps: [], fields: [], gridX: gx }
  const record = (s: number) => {
    run.steps.push(s)
    tasks.forEach((_, k) => run.accuracy[k].push(accuracyOn(params, k)))
  }
  record(0)
  const anchors: { fisher: Net; theta: Net }[] = []
  const memX: Rows = []
  const memY: number[] = []
  const recordEvery = Math.max(1, Math.floor(stepsPerTask / 20))
  const total = o.tasks * stepsPerTask
  for (let k = 0; k < o.tasks; k++) {
    const { x, y } = tasks[k]
    const n = x.length
    for (let t = 1; t <= stepsPerTask; t++) {
      const ids = toFlat(randint(keyOf('continual', o.seed, 'batch', k, t), [32], 0, n))
      const xb = [...rowsAt(x, ids), ...(o.method === 'replay' ? memX : [])]
      const yb = [...Array.from(ids, (i) => y[i]), ...(o.method === 'replay' ? memY : [])]
      const xbT = tensor(xb)
      const ybT = tensor(yb)
      params = step(params, (p) => {
        let loss = crossEntropy(logits(p, xbT), ybT)
        if (o.method === 'ewc')
          for (const a of anchors)
            p.forEach((l, i) => {
              const pen = add(
                sum(mul(a.fisher[i].w, square(sub(l.w, a.theta[i].w)))),
                sum(mul(a.fisher[i].b, square(sub(l.b, a.theta[i].b)))),
              )
              loss = add(loss, mul(o.lambda / 2, pen))
            })
        return loss
      }).params
      if (t % recordEvery === 0) record(k * stepsPerTask + t)
      if (t % 25 === 0) yield (k * stepsPerTask + t) / total
    }
    if (o.method === 'ewc') {
      // The empirical Fisher diagonal: mean squared per-example gradients of log p(y | x).
      const order = Array.from(toFlat(permutation(keyOf('continual', o.seed, 'fisher', k), n))).slice(0, 100)
      const fisher: Net = params.map((l) => ({ w: mul(l.w, 0), b: mul(l.b, 0) }))
      for (const i of order) {
        const { grad } = valueAndGrad((p: Net) =>
          crossEntropy(logits(p, tensor([x[i]])), tensor([y[i]]), { reduction: 'sum' }),
        )(params)
        grad.forEach((g, j) => {
          fisher[j] = {
            w: add(fisher[j].w, mul(square(g.w), 1 / order.length)),
            b: add(fisher[j].b, mul(square(g.b), 1 / order.length)),
          }
        })
      }
      anchors.push({ fisher, theta: params })
    }
    if (o.method === 'replay') {
      const keep = Array.from(toFlat(permutation(keyOf('continual', o.seed, 'memory', k), n))).slice(
        0,
        Math.min(o.memory, n),
      )
      for (const i of keep) {
        memX.push(x[i])
        memY.push(y[i])
      }
    }
    const pr = flat(softmax(logits(params, grid), -1))
    run.fields.push(Float64Array.from({ length: grid.length }, (_, i) => pr[2 * i + 1]))
  }
  return run
}

// ── MAML ──────────────────────────────────────────────────────────────────────────────────────────────────────────

export type SineTask = { amplitude: number; phase: number }

/** Sinusoid tasks y = A sin(x − φ), A uniform on [0.1, 5], φ uniform on [0, π]. */
function sineTasks(count: number, ...path: (string | number)[]): SineTask[] {
  const u = toFlat(uniform(keyOf(...path), [count, 2]))
  return Array.from({ length: count }, (_, i) => ({ amplitude: 0.1 + 4.9 * u[2 * i], phase: Math.PI * u[2 * i + 1] }))
}

/** k noiseless points of a task with x uniform on [−5, 5], as k × 1 tensors. */
function sineSamples(task: SineTask, k: number, ...path: (string | number)[]) {
  const x = Array.from(toFlat(uniform(keyOf(...path), [k], { low: -5, high: 5 })))
  return { x: tensor(x.map((v) => [v])), y: tensor(x.map((v) => [task.amplitude * Math.sin(v - task.phase)])), raw: x }
}

export type MamlCheckpoint = {
  step: number
  /** MAML's fits on the grid after 0, 1 and 10 adaptation steps. */
  maml: Float64Array[]
  pretrained: Float64Array[]
  /** Mean query MSE on 20 held-out tasks after 0 … 10 adaptation steps. */
  mamlCurve: Float64Array
  pretrainedCurve: Float64Array
}

export type MamlRun = {
  steps: number
  grid: Float64Array
  testTask: SineTask
  support: { x: number[]; y: number[] }
  truth: Float64Array
  checkpoints: MamlCheckpoint[]
}

/**
 * MAML (Finn, Abbeel and Levine 2017) on sinusoids: a 1 → 40 → 40 → 1 ReLU network on inputs scaled by 0.2; each
 * meta-update draws 8 tasks with 10 support and 10 query points, adapts by one inner step of size α and updates the
 * initialisation by Adam (1e-3) on the query loss, through the inner gradient (second order) or not (first order).
 * The baseline is pretrained by Adam on the same points as one regression. About 20 checkpoints.
 */
export function* mamlRun(o: {
  order: 'first' | 'second'
  innerRate: number
  steps: number
  seed: number
}): Generator<number, MamlRun> {
  const forward = (p: Net, x: Value) => applyNet(p, mul(0.2, x), relu)
  const mse = (p: Net, x: Value, y: Value) => mean(square(sub(forward(p, x), y)))
  const adapt = (p: Net, x: Value, y: Value, firstOrder: boolean): Net => {
    const { grad } = valueAndGrad((q: Net) => mse(q, x, y))(p)
    return p.map((l, i) => {
      const g = grad[i]
      return {
        w: sub(l.w, mul(o.innerRate, firstOrder ? stopGradient(g.w) : g.w)),
        b: sub(l.b, mul(o.innerRate, firstOrder ? stopGradient(g.b) : g.b)),
      }
    })
  }
  let theta = initNet([1, 40, 40, 1], o.seed, 'maml')
  let base = initNet([1, 40, 40, 1], o.seed, 'pretrained')
  const meta = trainer<Net>(1e-3, theta)
  const joint = trainer<Net>(1e-3, base)
  const testTask = sineTasks(1, 'maml', o.seed, 'test task')[0]
  const support = sineSamples(testTask, 10, 'maml', o.seed, 'test support')
  const grid = Float64Array.from({ length: 101 }, (_, i) => -5 + i / 10)
  const gridX = tensor(Array.from(grid, (v) => [v]))
  const truth = Float64Array.from(grid, (x) => testTask.amplitude * Math.sin(x - testTask.phase))
  const heldOut = sineTasks(20, 'maml', o.seed, 'held out').map((task, i) => ({
    support: sineSamples(task, 10, 'maml', o.seed, 'held support', i),
    query: sineSamples(task, 50, 'maml', o.seed, 'held query', i),
  }))
  const fits = (p0: Net) => {
    const out = [flat(forward(p0, gridX))]
    let p = p0
    for (let k = 1; k <= 10; k++) {
      p = adapt(p, support.x, support.y, true)
      if (k === 1 || k === 10) out.push(flat(forward(p, gridX)))
    }
    return out
  }
  const curve = (p0: Net) => {
    const c = new Float64Array(11)
    for (const h of heldOut) {
      let p = p0
      for (let k = 0; k <= 10; k++) {
        c[k] += scalar(mse(p, h.query.x, h.query.y)) / heldOut.length
        if (k < 10) p = adapt(p, h.support.x, h.support.y, true)
      }
    }
    return c
  }
  const checkpoint = (t: number): MamlCheckpoint => ({
    step: t,
    maml: fits(theta),
    pretrained: fits(base),
    mamlCurve: curve(theta),
    pretrainedCurve: curve(base),
  })
  const checkpoints = [checkpoint(0)]
  const every = Math.max(1, Math.round(o.steps / 20))
  for (let t = 1; t <= o.steps; t++) {
    const batches = sineTasks(8, 'maml', o.seed, 'tasks', t).map((task, i) => ({
      support: sineSamples(task, 10, 'maml', o.seed, 'support', t, i),
      query: sineSamples(task, 10, 'maml', o.seed, 'query', t, i),
    }))
    theta = meta(theta, (p) => {
      let total: Value = tensor(0)
      for (const b of batches)
        total = add(
          total,
          mul(1 / batches.length, mse(adapt(p, b.support.x, b.support.y, o.order === 'first'), b.query.x, b.query.y)),
        )
      return total
    }).params
    // The baseline sees the same points as one regression problem.
    base = joint(base, (p) => {
      let total: Value = tensor(0)
      for (const b of batches) total = add(total, mul(1 / batches.length, mse(p, b.query.x, b.query.y)))
      return total
    }).params
    if (t % every === 0 || t === o.steps) checkpoints.push(checkpoint(t))
    if (t % 10 === 0) yield t / o.steps
  }
  return {
    steps: o.steps,
    grid,
    testTask,
    support: { x: support.raw, y: Array.from(toFlat(support.y)) },
    truth,
    checkpoints,
  }
}
