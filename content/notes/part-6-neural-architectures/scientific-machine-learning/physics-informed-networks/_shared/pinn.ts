/**
 * Physics-informed networks for the figures of this chapter, composed from engine calls: the problems (heat, viscous
 * Burgers with its Cole–Hopf solution, a steep layer, convection) and one training run with the variants the notes
 * switch on: exact (hard) conditions through a lift and a distance, trainable coefficients fitted from observations,
 * loss weights balanced by the terms' gradient norms, collocation points resampled where the residual is large, random
 * Fourier-feature inputs, causal weights in time and a curriculum on a coefficient.
 *
 * The run is a generator of plain snapshots: Adam (the engine's `adam` transformation, one `valueAndGrad` per step)
 * with the variants applied before each step, then full-batch L-BFGS (`lbfgsAlgorithm` through `iterate`) on the
 * loss as it stands at the end of Adam (weights and points frozen, causal weights off). The input derivatives are the
 * engine's `partialDerivative` (nested forward mode), differentiated again in the weights by reverse mode.
 *
 * Sources: Raissi, Perdikaris and Karniadakis (2019) for the loss and the inverse problem; Lagaris et al. (1998) and
 * Sukumar and Srivastava (2022) for u = g + d·N; Wang, Sankaran, Wang and Perdikaris (2023, arXiv:2308.08468) for the
 * gradient-norm weights with a moving average, causal weights and Fourier features; Wu et al. (2023) for
 * residual-based resampling p ∝ |r|^k / E|r|^k + c; Krishnapriyan et al. (2021) for the curriculum.
 */
import { stopGradient, valueAndGrad } from 'omai-engine/autodiff'
import { partialDerivative } from 'omai-engine/dynamics/pde'
import { Tanh, type Params } from 'omai-engine/nn'
import { trapezoid } from 'omai-engine/numerics/quadrature'
import { adam, applyUpdates, flatObjective, globalNorm, lbfgsAlgorithm, type ParamTree } from 'omai-engine/optim'
import { categorical, keyFromPath, normal, scrambledSobol } from 'omai-engine/random'
import {
  add,
  concat,
  cos,
  cumsum,
  exp,
  fromStorage,
  item,
  matmul,
  mean,
  mul,
  sin,
  sliceAxis,
  square,
  sub,
  tanh,
  tensor,
  type Tensor,
  toFlat,
  treeLeaves,
  type Value,
} from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'
import { xavierMlp } from './network.ts'

/** A solution and its derivatives at the points, each [n, 1], with the points' coordinates (0 where not needed). */
export type FieldDerivatives = {
  readonly u: Value
  readonly ut: Value | number
  readonly ux: Value | number
  readonly uxx: Value | number
  readonly x: Value
  readonly t: Value | null
}

/** A boundary-value problem for u(x), or an initial-boundary value problem for u(x, t), with Dirichlet ends. */
export type FieldProblem = {
  readonly name: string
  readonly x: readonly [number, number]
  /** The time interval; absent for a steady problem. */
  readonly t?: readonly [number, number]
  /** The derivatives the residual reads. */
  readonly needs: readonly ('ux' | 'uxx' | 'ut')[]
  /** The coefficients of the equation at their true values, by name. */
  readonly coefficients: Readonly<Record<string, number>>
  /** The residual, zero where u solves the equation, given the coefficients as values. */
  readonly residual: (d: FieldDerivatives, c: Readonly<Record<string, Value | number>>) => Value
  readonly initial?: (x: number) => number
  readonly boundary: (t: number) => readonly [number, number]
  /** For hard conditions: a function of the points that meets every condition. */
  readonly lift?: (X: Value) => Value
  /** For hard conditions: a function of the points that is zero on the conditions, positive inside. */
  readonly distance?: (X: Value) => Value
  readonly solution?: (x: number, t: number) => number
}

const column = (X: Value, k: number): Value => sliceAxis(X, 1, k, k + 1)
const coefficient = (c: Readonly<Record<string, Value | number>>, name: string, fallback: number) => c[name] ?? fallback

/**
 * The solution of viscous Burgers' equation from u(x, 0) = −sin πx by the Cole–Hopf transform: a ratio of two Gaussian
 * integrals, taken by the trapezoid rule over the interval where the integrand is not negligible, with the largest
 * exponent factored out so that small ν does not overflow.
 */
export function burgersSolution(x: number, t: number, nu = 0.01 / Math.PI, nodes = 1201): number {
  if (t === 0) return -Math.sin(Math.PI * x)
  const k = 1 / (2 * Math.PI * nu)
  const half = Math.sqrt(4 * nu * t * (2 * k + 40))
  const h = (2 * half) / (nodes - 1)
  const etas = Array.from({ length: nodes }, (_, i) => -half + i * h)
  const exponents = etas.map((eta) => -k * Math.cos(Math.PI * (x - eta)) - (eta * eta) / (4 * nu * t))
  const top = Math.max(...exponents)
  const w = exponents.map((e) => Math.exp(e - top))
  const num = item(
    trapezoid(
      etas.map((eta, i) => Math.sin(Math.PI * (x - eta)) * w[i]),
      { dx: h },
    ),
  )
  const den = item(trapezoid(w, { dx: h }))
  return -num / den
}

/** Viscous Burgers' equation u_t + uu_x = νu_xx on [−1, 1] × [0, 1] from −sin πx with zero ends. */
export function burgersProblem(nu = 0.01 / Math.PI): FieldProblem {
  return {
    name: "Burgers' equation",
    x: [-1, 1],
    t: [0, 1],
    needs: ['ux', 'uxx', 'ut'],
    coefficients: { nu },
    residual: (d, c) => sub(add(d.ut, mul(d.u, d.ux)), mul(coefficient(c, 'nu', nu), d.uxx)),
    initial: (x) => -Math.sin(Math.PI * x),
    boundary: () => [0, 0],
    lift: (X) => mul(-1, sin(mul(column(X, 0), Math.PI))),
    distance: (X) => mul(column(X, 1), sub(1, square(column(X, 0)))),
    solution: (x, t) => burgersSolution(x, t, nu),
  }
}

/**
 * The heat equation u_t = κu_xx on [−1, 1] × [0, 1] from sin πx with zero ends, solution e^{−κπ²t} sin πx; lift
 * sin πx and distance s·t(1 − x²).
 */
export function heatProblem(kappa = 0.1, distanceScale = 1): FieldProblem {
  return {
    name: 'Heat equation',
    x: [-1, 1],
    t: [0, 1],
    needs: ['uxx', 'ut'],
    coefficients: { kappa },
    residual: (d, c) => sub(d.ut, mul(coefficient(c, 'kappa', kappa), d.uxx)),
    initial: (x) => Math.sin(Math.PI * x),
    boundary: () => [0, 0],
    lift: (X) => sin(mul(column(X, 0), Math.PI)),
    distance: (X) => mul(distanceScale, mul(column(X, 1), sub(1, square(column(X, 0))))),
    solution: (x, t) => Math.exp(-kappa * Math.PI * Math.PI * t) * Math.sin(Math.PI * x),
  }
}

/** −u″ = f on [0, 1] with exact solution tanh((x − ½)/ε), a layer of width about ε at the centre. */
export function layerProblem(epsilon = 0.02): FieldProblem {
  const e = epsilon
  const exact = (x: number) => Math.tanh((x - 0.5) / e)
  return {
    name: 'layer',
    x: [0, 1],
    needs: ['uxx'],
    coefficients: {},
    residual: (d) => {
      const z = tanh(mul(sub(d.x, 0.5), 1 / e))
      return add(d.uxx, mul(2 / (e * e), mul(z, sub(1, square(z)))))
    },
    boundary: () => [exact(0), exact(1)],
    lift: (X) => add(exact(0), mul(column(X, 0), exact(1) - exact(0))),
    distance: (X) => mul(4, mul(column(X, 0), sub(1, column(X, 0)))),
    solution: (x) => exact(x),
  }
}

/** Convection u_t + βu_x = 0 on [0, 2π] × [0, 1] from sin x with the exact end values; solution sin(x − βt). */
export function convectionProblem(beta = 10): FieldProblem {
  return {
    name: 'convection',
    x: [0, 2 * Math.PI],
    t: [0, 1],
    needs: ['ux', 'ut'],
    coefficients: { beta },
    residual: (d, c) => add(d.ut, mul(coefficient(c, 'beta', beta), d.ux)),
    initial: (x) => Math.sin(x),
    boundary: (t) => [Math.sin(-beta * t), Math.sin(2 * Math.PI - beta * t)],
    solution: (x, t) => Math.sin(x - beta * t),
  }
}

/** A term of the loss: the equation's residual, the initial and boundary misfits, and the misfit to data. */
export type LossTerm = 'residual' | 'initial' | 'boundary' | 'data'

/** Options of {@link pinnVariantRun}: plain data, every field optional. */
export type PinnVariantOptions = {
  hidden?: readonly number[]
  collocation?: number
  initialPoints?: number
  boundaryPoints?: number
  /** The starting weights of the terms (1 each unless given). */
  weights?: Partial<Record<LossTerm, number>>
  constraint?: 'soft' | 'hard'
  balancing?: 'fixed' | 'gradient-norm'
  balanceEvery?: number
  balanceAlpha?: number
  maxWeight?: number
  sampling?: 'fixed' | 'residual-adaptive'
  resampleEvery?: number
  resampleK?: number
  resampleC?: number
  fourier?: { count: number; scale: number } | null
  causal?: { epsilon: number; bins: number } | null
  /** The named coefficient rises linearly from `from` to its true value over the first `steps` Adam steps. */
  curriculum?: { name: string; from: number; steps: number } | null
  /** Coefficients to fit, by name, with their starting guesses (positive; fitted in log space). */
  trainable?: Readonly<Record<string, number>>
  /** Condition terms to leave out of the loss. */
  drop?: readonly LossTerm[]
  /** Observations of u: positions, times (time-dependent problems) and values. */
  data?: { x: readonly number[]; t?: readonly number[]; y: readonly number[] } | null
  adamSteps?: number
  learningRate?: number
  lbfgsSteps?: number
  seed?: number
  /** The snapshot grid's points in x and t. */
  grid?: readonly [number, number]
  every?: number
  /** Measure each term's gradient norm at every snapshot. */
  measureGradients?: boolean
}

/** A snapshot of a run: plain arrays, so a worker can send it. */
export type PinnSnapshot = {
  problem: string
  phase: 'adam' | 'lbfgs'
  /** Steps taken so far. */
  done: number
  finished: boolean
  error: string | null
  /** The number of network parameters. */
  parameters: number
  terms: LossTerm[]
  /** Per step: the weighted loss. */
  loss: number[]
  /** Per step and term: the term's mean squared value, unweighted. */
  termLoss: Record<LossTerm, number[]>
  /** Per step and term: the term's weight. */
  weights: Record<LossTerm, number[]>
  /** Per step and fitted coefficient: its estimate. */
  coefficients: Record<string, number[]>
  gradientSteps: number[]
  gradientNorms: Record<LossTerm, number[]>
  errorSteps: number[]
  /** The relative L2 error on the grid at those steps. */
  error2: number[]
  /** The largest misfit to the initial and boundary values, on the conditions' own points. */
  conditionError: number
  xs: number[]
  ts: number[]
  /** The network on the grid, n_t × n_x row-major, time outer. */
  prediction: number[]
  residual: number[]
  solution: number[] | null
  /** The collocation points now, flat rows of (x) or (x, t). */
  collocation: number[]
  causalWeights: number[] | null
}

/** The trained quantities: the network's parameters and the logs of the fitted coefficients. */
type Model = { net: Params; log: Record<string, Tensor> }

const columnOf = (v: readonly number[]): Tensor => fromStorage(Float64Array.from(v), [v.length, 1], 'float64')
const matrix = (rows: readonly (readonly number[])[], d: number): Tensor =>
  fromStorage(Float64Array.from(rows.flat()), [rows.length, d], 'float64')
const flat = (v: Value): number[] => toFlat(v)

/**
 * Train a physics-informed network on `problem` with the chosen variants, yielding a snapshot every `every` steps and
 * a final one with `finished` set (also returned). Deterministic in `seed`. An error during training, or a
 * non-finite loss, ends the run with a finished snapshot carrying its message.
 */
export function* pinnVariantRun(
  problem: FieldProblem,
  options: PinnVariantOptions = {},
): Generator<PinnSnapshot, PinnSnapshot> {
  const o = {
    hidden: [20, 20] as readonly number[],
    collocation: 200,
    initialPoints: 50,
    boundaryPoints: 25,
    constraint: 'soft' as 'soft' | 'hard',
    balancing: 'fixed' as 'fixed' | 'gradient-norm',
    balanceEvery: 100,
    balanceAlpha: 0.9,
    maxWeight: 1e6,
    sampling: 'fixed' as 'fixed' | 'residual-adaptive',
    resampleEvery: 250,
    resampleK: 1,
    resampleC: 1,
    fourier: null as { count: number; scale: number } | null,
    causal: null as { epsilon: number; bins: number } | null,
    curriculum: null as { name: string; from: number; steps: number } | null,
    trainable: {} as Readonly<Record<string, number>>,
    data: null as { x: readonly number[]; t?: readonly number[]; y: readonly number[] } | null,
    drop: [] as readonly LossTerm[],
    adamSteps: 1000,
    learningRate: 0.005,
    lbfgsSteps: 300,
    seed: 0,
    every: 50,
    measureGradients: false,
    ...options,
  }
  const timed = problem.t !== undefined
  const d = timed ? 2 : 1
  const [a, b] = problem.x
  const [t0, t1] = problem.t ?? [0, 0]
  const hard = o.constraint === 'hard'
  const { lift, distance } = problem
  if (hard && (!lift || !distance)) throw new Error(`pinnVariantRun: ${problem.name} has no lift and distance`)
  const key = (...path: (string | number)[]) => keyFromPath(o.seed, 'pinn-variants', ...path)

  // Inputs scaled to [−1, 1], then optionally lifted to Fourier features.
  const features = o.fourier ? mul(o.fourier.scale, normal(key('fourier'), [d, o.fourier.count])) : null
  const width = o.fourier ? 2 * o.fourier.count : d
  const net = xavierMlp([width, ...o.hidden, 1], () => new Tanh(), key('init'))
  const scaled = (X: Value): Value => {
    const xs = sub(mul(column(X, 0), 2 / (b - a)), (a + b) / (b - a))
    if (!timed) return xs
    const ts = sub(mul(column(X, 1), 2 / (t1 - t0)), (t0 + t1) / (t1 - t0))
    return concat([xs, ts], 1)
  }
  const field =
    (p: Model) =>
    (X: Value): Value => {
      let z = scaled(X)
      if (features) {
        const zb = matmul(z, features)
        z = concat([cos(zb), sin(zb)], 1)
      }
      const n = net.apply(p.net, z)
      return hard && lift && distance ? add(lift(X), mul(distance(X), n)) : n
    }
  const ramp: Record<string, number> = { ...problem.coefficients }
  const rampTo = (k: number) => {
    const cur = o.curriculum
    if (!cur) return
    const target = problem.coefficients[cur.name] ?? cur.from
    ramp[cur.name] = cur.from + (target - cur.from) * Math.min(1, k / Math.max(1, cur.steps))
  }
  rampTo(0)
  const coefficientsOf = (p: Model): Record<string, Value | number> => {
    const c: Record<string, Value | number> = { ...ramp }
    for (const k of Object.keys(o.trainable)) {
      const log = p.log[k]
      if (log) c[k] = exp(log)
    }
    return c
  }
  const residualAt = (p: Model, X: Value): Value => {
    const f = field(p)
    const has = (need: 'ux' | 'uxx' | 'ut') => problem.needs.includes(need)
    const ds: FieldDerivatives = {
      u: f(X),
      ux: has('ux') ? partialDerivative(f, 0, 1)(X) : 0,
      uxx: has('uxx') ? partialDerivative(f, 0, 2)(X) : 0,
      ut: has('ut') ? partialDerivative(f, 1, 1)(X) : 0,
      x: column(X, 0),
      t: timed ? column(X, 1) : null,
    }
    return problem.residual(ds, coefficientsOf(p))
  }

  // Collocation points: a scrambled Sobol set mapped onto the domain.
  const toDomain = (unit: number[], n: number) => {
    const rows: number[][] = []
    for (let i = 0; i < n; i++) {
      const r = [a + (b - a) * unit[i * d]]
      if (timed) r.push(t0 + (t1 - t0) * unit[i * d + 1])
      rows.push(r)
    }
    return rows
  }
  let points = toDomain(toFlat(scrambledSobol(key('collocation'), o.collocation, d)), o.collocation)
  let X = matrix(points, d)

  // Causal bins: an indicator matrix [M, n] with rows divided by their counts.
  const binsOf = (rows: number[][]): Tensor | null => {
    if (!o.causal || !timed) return null
    const M = o.causal.bins
    const ind = new Float64Array(M * rows.length)
    const counts = new Array<number>(M).fill(0)
    const bin = rows.map((r) => Math.min(M - 1, Math.floor(((r[1] - t0) / (t1 - t0)) * M)))
    bin.forEach((k) => counts[k]++)
    bin.forEach((k, i) => (ind[k * rows.length + i] = 1 / Math.max(1, counts[k])))
    return fromStorage(ind, [M, rows.length], 'float64')
  }
  let bins = binsOf(points)
  let causalOn = true

  // Condition points and values.
  const initialRows: number[][] = []
  const initialValues: number[] = []
  const boundaryRows: number[][] = []
  const boundaryValues: number[] = []
  if (timed) {
    for (let j = 0; j < o.initialPoints; j++) {
      const x = a + ((b - a) * j) / (o.initialPoints - 1)
      initialRows.push([x, t0])
      initialValues.push(problem.initial?.(x) ?? 0)
    }
    for (let k = 0; k < o.boundaryPoints; k++) {
      const t = t0 + ((t1 - t0) * k) / (o.boundaryPoints - 1)
      const [ga, gb] = problem.boundary(t)
      boundaryRows.push([a, t], [b, t])
      boundaryValues.push(ga, gb)
    }
  } else {
    const [ga, gb] = problem.boundary(0)
    boundaryRows.push([a], [b])
    boundaryValues.push(ga, gb)
  }
  const X0 = initialRows.length ? matrix(initialRows, d) : null
  const Y0 = columnOf(initialValues)
  const Xb = matrix(boundaryRows, d)
  const Yb = columnOf(boundaryValues)
  const data = o.data
  const Xd = data
    ? matrix(
        data.x.map((x, i) => (timed ? [x, data.t?.[i] ?? 0] : [x])),
        d,
      )
    : null
  const Yd = data ? columnOf(data.y) : null

  const terms: LossTerm[] = ['residual']
  if (!hard && timed && !o.drop.includes('initial')) terms.push('initial')
  if (!hard && !o.drop.includes('boundary')) terms.push('boundary')
  if (data) terms.push('data')
  const weight: Record<LossTerm, number> = { residual: 1, initial: 1, boundary: 1, data: 1, ...o.weights }

  const termValue = (p: Model, term: LossTerm): Value => {
    if (term === 'residual') {
      const r2 = square(residualAt(p, X))
      if (!bins || !causalOn || !o.causal) return mean(r2)
      const per = matmul(bins, r2)
      const fixed = stopGradient(per)
      const w = exp(mul(-o.causal.epsilon, sub(cumsum(fixed, 0), fixed)))
      return mean(mul(w, per))
    }
    if (term === 'initial' && X0) return mean(square(sub(field(p)(X0), Y0)))
    if (term === 'boundary') return mean(square(sub(field(p)(Xb), Yb)))
    if (term === 'data' && Xd && Yd) return mean(square(sub(field(p)(Xd), Yd)))
    return tensor(0)
  }
  const totalLoss = (p: Model): Value => {
    let total: Value = tensor(0)
    for (const term of terms) total = add(total, mul(weight[term], termValue(p, term)))
    return total
  }

  // Grid for snapshots.
  const [nx, nt] = o.grid ?? (timed ? [81, 41] : [201, 1])
  const xs = Array.from({ length: nx }, (_, i) => a + ((b - a) * i) / (nx - 1))
  const ts = timed ? Array.from({ length: nt }, (_, i) => t0 + ((t1 - t0) * i) / (nt - 1)) : [0]
  const gridRows: number[][] = []
  for (const t of ts) for (const x of xs) gridRows.push(timed ? [x, t] : [x])
  const G = matrix(gridRows, d)
  const exactAt = problem.solution
  const solution = exactAt ? gridRows.map((r) => exactAt(r[0], timed ? r[1] : 0)) : null
  const solutionNorm = solution ? Math.hypot(...solution) : NaN
  const conditionRows = matrix([...initialRows, ...boundaryRows], d)
  const conditionValues = [...initialValues, ...boundaryValues]

  let model: Model = {
    net: net.params,
    log: Object.fromEntries(Object.entries(o.trainable).map(([k, v]) => [k, tensor(Math.log(v))])),
  }
  const parameters = treeLeaves(model.net).reduce((s, leaf) => s + toFlat(leaf).length, 0)
  const byTerm = () => Object.fromEntries(terms.map((t) => [t, [] as number[]])) as Record<LossTerm, number[]>
  const history = {
    loss: [] as number[],
    termLoss: byTerm(),
    weights: byTerm(),
    coefficients: Object.fromEntries(Object.keys(o.trainable).map((k) => [k, [] as number[]])) as Record<
      string,
      number[]
    >,
    gradientSteps: [] as number[],
    gradientNorms: byTerm(),
    errorSteps: [] as number[],
    error2: [] as number[],
  }
  const termGradients = (p: Model) =>
    terms.map((term) => item(globalNorm(valueAndGrad((q: Model) => termValue(q, term))(p).grad as ParamTree)))
  const record = (p: Model, loss: number) => {
    history.loss.push(loss)
    for (const term of terms) {
      history.termLoss[term].push(item(termValue(p, term)))
      history.weights[term].push(weight[term])
    }
    for (const k of Object.keys(o.trainable)) {
      const log = p.log[k]
      history.coefficients[k].push(log ? Math.exp(item(log)) : NaN)
    }
  }
  let done = 0
  let phase: 'adam' | 'lbfgs' = 'adam'
  const snapshot = (finished: boolean, error: string | null = null): PinnSnapshot => {
    const prediction = flat(field(model)(G))
    const residual = flat(residualAt(model, G))
    if (solution) {
      let s = 0
      for (let i = 0; i < prediction.length; i++) s += (prediction[i] - solution[i]) ** 2
      history.errorSteps.push(done)
      history.error2.push(Math.sqrt(s) / solutionNorm)
    }
    if (o.measureGradients) {
      history.gradientSteps.push(done)
      termGradients(model).forEach((g, i) => history.gradientNorms[terms[i]].push(g))
    }
    const atConditions = flat(field(model)(conditionRows))
    let causalWeights: number[] | null = null
    if (bins && o.causal) {
      const epsilon = o.causal.epsilon
      const per = flat(matmul(bins, square(residualAt(model, X))))
      let cum = 0
      causalWeights = per.map((l) => {
        const w = Math.exp(-epsilon * cum)
        cum += l
        return w
      })
    }
    const copy = <K extends string>(r: Record<K, number[]>) =>
      Object.fromEntries(Object.entries<number[]>(r).map(([k, v]) => [k, [...v]])) as Record<K, number[]>
    return {
      problem: problem.name,
      phase,
      done,
      finished,
      error,
      parameters,
      terms,
      loss: [...history.loss],
      termLoss: copy(history.termLoss),
      weights: copy(history.weights),
      coefficients: copy(history.coefficients),
      gradientSteps: [...history.gradientSteps],
      gradientNorms: copy(history.gradientNorms),
      errorSteps: [...history.errorSteps],
      error2: [...history.error2],
      conditionError: atConditions.reduce((m, v, i) => Math.max(m, Math.abs(v - conditionValues[i])), 0),
      xs,
      ts,
      prediction,
      residual,
      solution,
      collocation: points.flat(),
      causalWeights,
    }
  }

  try {
    yield snapshot(false)
    // Adam with the variants, applied before each step.
    const rule = adam({ learningRate: o.learningRate })
    let ruleState = rule.init(model as unknown as ParamTree)
    const step = valueAndGrad((p: Model) => totalLoss(p))
    for (let k = 1; k <= o.adamSteps; k++) {
      rampTo(k)
      if (o.balancing === 'gradient-norm' && (k - 1) % o.balanceEvery === 0) {
        const norms = termGradients(model)
        const total = norms.reduce((s, g) => s + g, 0)
        terms.forEach((term, i) => {
          const target = norms[i] > 0 ? total / norms[i] : weight[term]
          weight[term] = Math.min(o.maxWeight, o.balanceAlpha * weight[term] + (1 - o.balanceAlpha) * target)
        })
      }
      if (o.sampling === 'residual-adaptive' && k > 1 && (k - 1) % o.resampleEvery === 0) {
        const n = 10 * o.collocation
        const pool = toDomain(toFlat(scrambledSobol(key('pool', k), n, d)), n)
        const r = flat(residualAt(model, matrix(pool, d))).map((v) => Math.abs(v) ** o.resampleK)
        const m = r.reduce((s, v) => s + v, 0) / r.length || 1
        const picks = toFlat(
          categorical(
            key('draw', k),
            r.map((v) => v / m + o.resampleC),
            [o.collocation],
          ),
        )
        points = picks.map((i) => pool[i])
        X = matrix(points, d)
        bins = binsOf(points)
      }
      const { value, grad } = step(model)
      const { updates, state } = rule.update(grad as unknown as ParamTree, ruleState, model as unknown as ParamTree)
      ruleState = state
      model = applyUpdates(model as unknown as ParamTree, updates) as unknown as Model
      done++
      const loss = item(value)
      record(model, loss)
      if (!Number.isFinite(loss)) return snapshot(true, 'the loss diverged')
      if (k % o.every === 0 && !(k === o.adamSteps && o.lbfgsSteps === 0)) yield snapshot(false)
    }
    // L-BFGS on the loss as it stands: weights and points frozen, causal weights off.
    if (o.lbfgsSteps > 0) {
      phase = 'lbfgs'
      causalOn = false
      const objective = (p: ParamTree) => totalLoss(p as unknown as Model)
      const { unravel } = flatObjective(objective, model as unknown as ParamTree)
      const run = iterate(lbfgsAlgorithm(objective, model as unknown as ParamTree, { gradTol: 1e-9, ftol: 0 }), {
        maxSteps: o.lbfgsSteps,
      })
      run.next() // the starting state
      let k = 0
      for (const { state, status } of run) {
        k++
        if (!Number.isFinite(state.value)) break
        model = unravel(state.x) as unknown as Model
        done++
        record(model, state.value)
        if (state.stop !== undefined || (status !== undefined && status !== 'completed')) break
        if (k % o.every === 0 && k < o.lbfgsSteps) yield snapshot(false)
      }
    }
    return snapshot(true)
  } catch (e) {
    return snapshot(true, e instanceof Error ? e.message : String(e))
  }
}
