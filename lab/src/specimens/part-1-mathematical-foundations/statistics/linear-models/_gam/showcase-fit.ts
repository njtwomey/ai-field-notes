/**
 * The compute behind the two GAM showcases. A worker (`showcase.worker.ts`) runs the heavy part: λ by REML or GCV/UBRE
 * (`fitGam`), then every fitter of one penalised objective at that λ, iteration by iteration: P-IRLS
 * (`gamAlgorithm`), backfitting (`backfittingAlgorithm`), and gradient descent, SGD, Adam and L-BFGS from omai's
 * optimisers on J(β) = [D(β) + βᵀS_λβ]/(2n), written with tensor ops so autodiff gives its gradient. For expectiles the
 * deviance is the asymmetric squared loss Σ|τ − 1[r < 0]| r², and P-IRLS is LAWS: weighted `fitGam` fits whose
 * weights |τ − 1[y < η]| are refreshed after each pass until they stop changing. A run returns plain arrays: the
 * coefficients at every iteration and the design `layout`, from which the page rebuilds the fitted model at any step
 * (`problemFromLayout` + `fitContext`) without building a basis.
 */
import {
  assemblePenalty,
  backfittingAlgorithm,
  bandFromDesign,
  type ConstraintBlock,
  evaluateDesign,
  fitContext,
  type GamFitContext,
  fitGam,
  GAM_DEFAULTS,
  type GamHyper,
  type GamProblem,
  gamAlgorithm,
  gamProblem,
  type GamState,
  type GamTerm,
  gamSolution,
  gcvScore,
  linear,
  type PenaltyStructure,
  remlScore,
  s,
  ubreScore,
  workingResponse,
} from 'omai-engine/gam'
import { expectile } from 'omai-engine/losses'
import { eigvalsh } from 'omai-engine/numerics/linalg'
import {
  adam,
  flatObjective,
  gradientAlgorithm,
  gradientDescentAlgorithm,
  lbfgsAlgorithm,
  sgd,
} from 'omai-engine/optim'
import { add, div, fromStorage, item, matmul, mul, sum, take, toFlat, type Value } from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'
import { type FamilyName, familyOf, knownScaleOf, type LinkName } from './showcase-data'

export type FitMethod = 'p-irls' | 'backfitting' | 'gradient-descent' | 'sgd' | 'adam' | 'lbfgs'
export type SmoothingChoice = 'reml' | 'gcv' | 'fixed'

/** One fitter and its settings. */
export type RunRequest = {
  readonly method: FitMethod
  /** The most iterations. */
  readonly steps: number
  /** Gradient descent and SGD: the step in units of 1/L, for L the curvature of J at the optimum. */
  readonly stepScale?: number
  /** SGD: examples per step. */
  readonly batch?: number
  /** Adam: the learning rate. */
  readonly learningRate?: number
  /** L-BFGS: curvature pairs kept. */
  readonly memory?: number
}

/** One feature's term as plain data (it crosses to the worker): its basis and the basis's settings. */
export type TermChoice = {
  readonly feature: number
  /** P-spline, cyclic P-spline, thin plate, or a linear term. */
  readonly basis: 'ps' | 'cc' | 'tp' | 'linear'
  readonly k: number
  /** P-spline: the B-spline degree and the order of the difference penalty. */
  readonly degree?: number
  readonly order?: number
  /** P-spline: a shape constraint, fitted as a quadratic program at each P-IRLS step. */
  readonly shape?: 'increasing' | 'decreasing' | 'convex' | 'concave'
}

/** The engine's term of a choice. */
export function termOf(c: TermChoice): GamTerm {
  const label = `x${c.feature + 1}`
  switch (c.basis) {
    case 'linear':
      return linear(c.feature, label)
    case 'cc':
      return s(c.feature, { basis: 'cc', k: c.k, label })
    case 'tp':
      return s(c.feature, { basis: 'tp', k: c.k, label })
    default:
      return s(c.feature, {
        basis: 'ps',
        k: c.k,
        ...(c.degree === undefined ? {} : { degree: c.degree }),
        ...(c.order === undefined ? {} : { order: c.order }),
        ...(c.shape === undefined ? {} : { shape: c.shape }),
        label,
      })
  }
}

/** A model to fit: data, terms, family and link, and how λ is chosen (`lambda` for every penalty when fixed). */
export type ModelSpec = {
  readonly rows: readonly (readonly number[])[]
  readonly y: readonly number[]
  readonly terms: readonly TermChoice[]
  readonly family: FamilyName
  readonly link: LinkName
  readonly smoothing: SmoothingChoice
  readonly lambda: number
}

/** The design of a fitted problem as plain arrays: enough to rebuild the model at any coefficients on the page. */
export type Layout = {
  readonly n: number
  readonly p: number
  readonly nFeatures: number
  /** The design `[n, p]`, row-major (column 0 the intercept). */
  readonly X: Float64Array
  readonly structure: PenaltyStructure
  readonly constraints?: ConstraintBlock
  /** Each term's label, covariate, first column and width, and whether it is penalised. */
  readonly terms: readonly {
    readonly label: string
    readonly feature: number
    readonly offset: number
    readonly width: number
    readonly smooth: boolean
  }[]
  /** The design at each grid of rows the run was asked for, `[m, p]` row-major. */
  readonly grids: readonly Float64Array[]
  /** The prior weights. */
  readonly prior: Float64Array
}

/** One fitter's iterations. */
export type RunTrace = {
  readonly method: FitMethod
  /** The coefficients at each iteration (iteration 0 is the flat start). */
  readonly betas: number[][]
  /** J and ‖∇J‖ at each iteration (J on the final λ). */
  readonly objective: number[]
  readonly gradNorm: number[]
  /** The step size of each iteration (NaN where the method has none). */
  readonly stepSize: number[]
  /** The first iteration the method called converged, or −1. */
  readonly converged: number
  readonly diverged: boolean
  /** Why the method did not run, when it did not. */
  readonly note?: string
}

/** The smoothing criterion a choice means for a family: GCV becomes UBRE when the scale is known. */
export const criterionOf = (smoothing: SmoothingChoice, family: FamilyName): 'reml' | 'gcv' | 'ubre' =>
  smoothing === 'gcv' ? (knownScaleOf(family) === undefined ? 'gcv' : 'ubre') : 'reml'

export const CRITERION_NAME = { reml: 'REML', gcv: 'GCV', ubre: 'UBRE' } as const

function hyperOf(spec: ModelSpec, sp?: readonly number[]): GamHyper {
  const fixed = sp !== undefined || spec.smoothing === 'fixed'
  return {
    ...GAM_DEFAULTS,
    terms: spec.terms.map(termOf),
    family: familyOf(spec.family, spec.link),
    method: fixed ? 'fixed' : criterionOf(spec.smoothing, spec.family),
    ...(sp === undefined ? {} : { sp }),
    maxIter: 200,
  }
}

/** The problem of a spec, with prior weights when given. */
export function problemOf(spec: ModelSpec, weights?: readonly number[]): GamProblem {
  return gamProblem(
    spec.rows.map((r) => [...r]),
    [...spec.y],
    hyperOf(spec),
    weights === undefined ? undefined : [...weights],
  )
}

/** The layout of a problem, with the design at the given grids of rows. */
export function layoutOf(problem: GamProblem, grids: readonly (readonly (readonly number[])[])[]): Layout {
  const { design } = problem
  return {
    n: design.n,
    p: design.p,
    nFeatures: design.nFeatures,
    X: design.X,
    structure: problem.structure,
    ...(design.constraints === undefined ? {} : { constraints: design.constraints }),
    terms: design.terms.map((t) => ({
      label: t.label,
      feature: t.term.features[0] ?? 0,
      offset: t.offset,
      width: t.width,
      smooth: t.penalties.length > 0,
    })),
    grids: grids.map(
      (rows) =>
        evaluateDesign(
          design,
          rows.map((r) => [...r]),
        ).X,
    ),
    prior: problem.prior,
  }
}

/**
 * The problem of a layout, for the page: the design's matrices without its bases, which is all `fitContext`,
 * `workingResponse` and `bandFromDesign` read.
 */
export function problemFromLayout(
  layout: Layout,
  y: readonly number[],
  family: FamilyName,
  link: LinkName,
): GamProblem {
  const f = familyOf(family, link)
  return {
    design: {
      n: layout.n,
      p: layout.p,
      nFeatures: layout.nFeatures,
      X: layout.X,
      terms: [],
      nPenalties: layout.structure.blocks.length,
      ...(layout.constraints === undefined ? {} : { constraints: layout.constraints }),
    },
    structure: layout.structure,
    y: Float64Array.from(y),
    prior: layout.prior,
    family: f,
    link: f.defaultLink,
    knownScale: knownScaleOf(family),
  }
}

/** X β at every row of a row-major `[m, p]` matrix. */
export function rowsTimes(X: Float64Array, beta: readonly number[]): number[] {
  const p = beta.length
  const m = X.length / p
  return Array.from(
    toFlat(matmul(fromStorage(X, [m, p], 'float64'), fromStorage(Float64Array.from(beta), [p], 'float64'))),
  )
}

/** A state of the fit at coefficients β (the scale given), for `fitContext`. */
export function stateAt(
  problem: GamProblem,
  beta: readonly number[],
  logLambda: readonly number[],
  scale: number,
): GamState {
  const eta = rowsTimes(problem.design.X, beta)
  const mu = problem.link.inverse(eta)
  const dev = item(problem.family.deviance(problem.y, mu, problem.prior))
  return {
    iteration: 0,
    beta: [...beta],
    eta,
    logLambda: [...logLambda],
    deviance: dev,
    penalisedDeviance: dev,
    edf: Number.NaN,
    edfTerms: [],
    criterion: Number.NaN,
    scale,
    converged: false,
  }
}

// ── Objectives ────────────────────────────────────────────────────────────────────────────────────────────────────

/** The data part of an objective: the deviance (or asymmetric loss) of responses y at predictors η, with weights. */
type DataTerm = (y: Value, eta: Value, w: Value) => Value

const devianceTerm =
  (problem: GamProblem): DataTerm =>
  (y, eta, w) =>
    sum(mul(w, problem.family.unitDeviance(y, problem.link.inverse(eta))))
const expectileTerm =
  (tau: number): DataTerm =>
  (y, eta) =>
    expectile(eta, y, { tau, reduction: 'sum' })

/**
 * J(β) = [data(β) + βᵀSβ]/(2n), with data(β) summed over a batch (and scaled to the whole set) when indices are given:
 * the objective every gradient method minimises.
 */
function objectiveOf(problem: GamProblem, S: Float64Array, data: DataTerm) {
  const { n, p, X } = problem.design
  const Xt = fromStorage(X, [n, p], 'float64')
  const yt = fromStorage(problem.y, [n], 'float64')
  const wt = fromStorage(problem.prior, [n], 'float64')
  const St = fromStorage(S, [p, p], 'float64')
  return (beta: Value, batch?: readonly number[]): Value => {
    const penalty = div(sum(mul(beta, matmul(St, beta))), 2 * n)
    if (batch === undefined) return add(div(data(yt, matmul(Xt, beta), wt), 2 * n), penalty)
    const idx = [...batch]
    const part = data(take(yt, idx), matmul(take(Xt, idx, 0), beta), take(wt, idx))
    return add(div(part, 2 * batch.length), penalty)
  }
}

/** The coefficients of the flat start: the intercept at g(weighted mean of y), every other coefficient 0. */
function flatStart(problem: GamProblem, intercept?: number): number[] {
  const { y, prior } = problem
  let sw = 0
  let sy = 0
  for (let i = 0; i < y.length; i++) {
    sw += prior[i] ?? 0
    sy += (prior[i] ?? 0) * (y[i] ?? 0)
  }
  const mean = sy / sw
  const start = new Array<number>(problem.design.p).fill(0)
  start[0] = intercept ?? toFlat(problem.link.link([mean]))[0] ?? 0
  return start
}

/**
 * The largest eigenvalue L of (XᵀWX + S)/n at a state, the curvature of J there, and its condition number L/μ for μ
 * the smallest eigenvalue.
 */
function curvatureAt(problem: GamProblem, state: GamState, S: Float64Array): { curvature: number; condition: number } {
  const ctx = fitContext(problem, state)
  const p = problem.design.p
  const H = Float64Array.from(ctx.information, (v, i) => (v + (S[i] ?? 0)) / problem.design.n)
  const w = Array.from(toFlat(eigvalsh(fromStorage(H, [p, p], 'float64'))))
  const curvature = Math.max(...w)
  return { curvature, condition: curvature / Math.max(Math.min(...w), Number.MIN_VALUE) }
}

// ── Runs ──────────────────────────────────────────────────────────────────────────────────────────────────────────

type Iterate = { beta: ArrayLike<number>; stepSize: number; converged: boolean }

/**
 * One fitter's iterates, as a trace: J and ‖∇J‖ evaluated afresh at each, cut where the run diverges (J not finite or
 * a million times its start).
 */
function traceOf(
  method: FitMethod,
  iterates: Iterable<Iterate>,
  steps: number,
  value: ReturnType<typeof flatObjective>,
  start: number[],
): RunTrace {
  const betas: number[][] = []
  const objective: number[] = []
  const gradNorm: number[] = []
  const stepSize: number[] = []
  let converged = -1
  let diverged = false
  let first = Number.NaN
  for (const it of iterates) {
    const beta = betas.length === 0 ? start : Array.from(it.beta)
    const { value: j, grad } = value.valueAndGrad(Float64Array.from(beta))
    if (betas.length === 0) first = j
    if (!Number.isFinite(j) || Math.abs(j) > 1e6 * Math.max(1, Math.abs(first))) {
      diverged = true
      break
    }
    betas.push(beta)
    objective.push(j)
    gradNorm.push(Math.sqrt(grad.reduce((s, g) => s + g * g, 0)))
    stepSize.push(it.stepSize)
    if (converged < 0 && it.converged) converged = betas.length - 1
    if (betas.length > steps) break
  }
  return { method, betas, objective, gradNorm, stepSize, converged, diverged }
}

/** Everything a set of fitters at fixed λ shares. */
type Fitters = {
  readonly problem: GamProblem
  readonly hyper: GamHyper
  readonly objective: (beta: Value, batch?: readonly number[]) => Value
  readonly start: number[]
  readonly curvature: number
  /** The coefficients of P-IRLS's own iterations (LAWS for expectiles), when the caller has them already. */
  readonly ownIterates?: Iterate[]
}

function runOne(f: Fitters, request: RunRequest, seed: number): RunTrace {
  const { problem, hyper, objective, start, curvature } = f
  const whole = flatObjective((b: Value) => objective(b), start)
  const steps = request.steps
  const unavailable = (note: string): RunTrace => ({
    method: request.method,
    betas: [],
    objective: [],
    gradNorm: [],
    stepSize: [],
    converged: -1,
    diverged: false,
    note,
  })
  const constrained = problem.design.constraints !== undefined
  switch (request.method) {
    case 'p-irls': {
      const own =
        f.ownIterates ??
        Array.from(iterate(gamAlgorithm(problem, hyper), { seed, maxSteps: steps }), ({ state }) => ({
          beta: state.beta,
          stepSize: Number.NaN,
          converged: state.converged,
        }))
      return traceOf('p-irls', own, steps, whole, start)
    }
    case 'backfitting': {
      if (constrained)
        return unavailable('backfitting has no shape constraints: P-IRLS solves them as quadratic programs')
      const iterates = Array.from(
        iterate(backfittingAlgorithm(problem, { ...hyper, tol: 1e-10 }), { seed, maxSteps: steps }),
        ({ state }) => ({ beta: state.beta, stepSize: Number.NaN, converged: state.converged }),
      )
      return traceOf('backfitting', iterates, steps, whole, start)
    }
    default:
      break
  }
  if (constrained)
    return unavailable('gradient methods have no shape constraints: P-IRLS solves them as quadratic programs')
  const gradTol = 1e-10
  const fromVector = (
    state: { readonly x: ArrayLike<number>; readonly stop?: { readonly status: string } },
    stepSize: number,
  ): Iterate => ({
    beta: state.x,
    stepSize,
    converged: state.stop?.status === 'converged',
  })
  switch (request.method) {
    case 'gradient-descent': {
      const rate = (request.stepScale ?? 1) / curvature
      const alg = gradientDescentAlgorithm((b: Value) => objective(b), start, {
        step: 'fixed',
        learningRate: rate,
        gradTol,
      })
      return traceOf(
        'gradient-descent',
        Array.from(iterate(alg, { seed, maxSteps: steps }), ({ state }) => fromVector(state, rate)),
        steps,
        whole,
        start,
      )
    }
    case 'sgd': {
      const rate = (request.stepScale ?? 0.5) / curvature
      const alg = gradientAlgorithm(objective, start, {
        optimiser: (lr) => sgd({ learningRate: lr }),
        learningRate: rate,
        batch: Math.max(1, Math.min(request.batch ?? 32, problem.design.n)),
        batches: { n: problem.design.n },
        gradTol,
      })
      return traceOf(
        'sgd',
        Array.from(iterate(alg, { seed, maxSteps: steps }), ({ state }) => fromVector(state, state.lr)),
        steps,
        whole,
        start,
      )
    }
    case 'adam': {
      const alg = gradientAlgorithm(objective, start, {
        optimiser: (lr) => adam({ learningRate: lr }),
        learningRate: request.learningRate ?? 0.05,
        gradTol,
      })
      return traceOf(
        'adam',
        Array.from(iterate(alg, { seed, maxSteps: steps }), ({ state }) => fromVector(state, state.lr)),
        steps,
        whole,
        start,
      )
    }
    default: {
      const alg = lbfgsAlgorithm((b: Value) => objective(b), start, {
        memory: request.memory ?? 10,
        gradTol,
        ftol: 0,
      })
      return traceOf(
        'lbfgs',
        Array.from(iterate(alg, { seed, maxSteps: steps }), ({ state }) => fromVector(state, Number.NaN)),
        steps,
        whole,
        start,
      )
    }
  }
}

/** The criterion of a converged fixed-λ state (the working model's REML, GCV or UBRE score). */
function scoreAt(problem: GamProblem, state: GamState, criterion: 'reml' | 'gcv' | 'ubre'): number {
  const { solution } = gamSolution(problem, state)
  let n = 0
  for (const w of problem.prior) if (w > 0) n++
  if (criterion === 'gcv') return gcvScore(solution, n)
  if (criterion === 'ubre') return ubreScore(solution, n, problem.knownScale ?? 1)
  return remlScore(solution, {
    n,
    scale: problem.knownScale,
    structure: problem.structure,
    logLambda: state.logLambda,
  })
}

/** The criterion and the total EDF of fixed-λ fits, one common λ for every penalty, over a grid of log λ. */
export function smoothingPath(
  problem: GamProblem,
  hyper: GamHyper,
  logLambdas: readonly number[],
  criterion: 'reml' | 'gcv' | 'ubre',
): { criterion: number[]; edf: number[] } {
  const nPen = problem.structure.blocks.length
  const out = { criterion: [] as number[], edf: [] as number[] }
  for (const l of logLambdas) {
    const sp = new Array<number>(nPen).fill(Math.exp(l))
    try {
      const { state } = fitGam(problem, { ...hyper, method: 'fixed', sp })
      out.criterion.push(scoreAt(problem, state, criterion))
      out.edf.push(state.edf)
    } catch {
      out.criterion.push(Number.NaN)
      out.edf.push(Number.NaN)
    }
  }
  return out
}

// ── The GAM showcase's run ────────────────────────────────────────────────────────────────────────────────────────

export type GamRunInput = {
  readonly kind: 'gam'
  readonly spec: ModelSpec
  readonly requests: readonly RunRequest[]
  /** Rows at which the page draws (one grid per feature). */
  readonly grids: readonly (readonly (readonly number[])[])[]
}

export type GamRunResult = {
  readonly layout: Layout
  /** λ per penalty, and the criterion where it settled (NaN when fixed). */
  readonly lambdas: number[]
  readonly criterion: number
  readonly scale: number
  readonly optimum: { readonly beta: number[]; readonly objective: number }
  readonly curvature: number
  /** The condition number of J's Hessian at the optimum. */
  readonly condition: number
  /** The deviance of the flat start (the intercept-only model). */
  readonly nullDeviance: number
  readonly runs: RunTrace[]
}

/** λ by the spec's criterion, then every requested fitter of J at that λ. */
export function gamRun(input: GamRunInput, progress: (share: number) => void): GamRunResult {
  const { spec } = input
  const problem = problemOf(spec)
  const nPen = problem.structure.blocks.length
  const chosen =
    spec.smoothing === 'fixed' || nPen === 0
      ? { sp: new Array<number>(nPen).fill(spec.lambda), criterion: Number.NaN }
      : (() => {
          const { state } = fitGam(problem, hyperOf(spec))
          return { sp: state.logLambda.map(Math.exp), criterion: state.criterion }
        })()
  progress(0.2)
  const hyper = hyperOf(spec, chosen.sp)
  const optimum = fitGam(problem, hyper).state
  const S = assemblePenalty(problem.structure, optimum.logLambda)
  const objective = objectiveOf(problem, S, devianceTerm(problem))
  const start = flatStart(problem)
  const { curvature, condition } = curvatureAt(problem, optimum, S)
  const fitters: Fitters = { problem, hyper, objective, start, curvature }
  const runs = input.requests.map((r, i) => {
    const run = runOne(fitters, r, 0)
    progress(0.2 + (0.8 * (i + 1)) / input.requests.length)
    return run
  })
  const best = flatObjective((b: Value) => objective(b), start).value(Float64Array.from(optimum.beta))
  const lowest = Math.min(best, ...runs.flatMap((r) => r.objective))
  return {
    layout: layoutOf(problem, input.grids),
    lambdas: chosen.sp,
    criterion: chosen.criterion,
    scale: optimum.scale,
    optimum: { beta: optimum.beta, objective: lowest },
    curvature,
    condition,
    nullDeviance: stateAt(problem, start, optimum.logLambda, optimum.scale).deviance,
    runs,
  }
}

export type ProfileInput = {
  readonly kind: 'profile'
  readonly spec: ModelSpec
  readonly logLambdas: readonly number[]
}

/** The spec's criterion over a common λ for every smooth. */
export function profileRun(input: ProfileInput): { criterion: number[]; edf: number[] } {
  const problem = problemOf(input.spec)
  return smoothingPath(
    problem,
    hyperOf(input.spec),
    input.logLambdas,
    criterionOf(input.spec.smoothing, input.spec.family),
  )
}

// ── The expectile showcase's run ──────────────────────────────────────────────────────────────────────────────────

export type ExpectileRunInput = {
  readonly kind: 'expectile'
  /** The smooth on a Gaussian (identity) problem for the expectiles; the family and link for the family GAM. */
  readonly spec: ModelSpec
  /** The expectile levels to fit, or none for the family GAM. */
  readonly taus: readonly number[]
  readonly request: RunRequest
  readonly grid: readonly (readonly number[])[]
  readonly logLambdas: readonly number[]
}

/** One trained model of the expectile showcase. */
export type TrainedModel = {
  /** τ for an expectile; null for the family GAM's mean. */
  readonly tau: number | null
  readonly run: RunTrace
  /** The share of the data below the curve at each iteration. */
  readonly below: number[]
  readonly best: number
  readonly lambdas: number[]
  readonly criterion: number
  readonly scale: number
  /** The prior weights of the model's problem at the optimum (the asymmetric weights for an expectile). */
  readonly weights: number[]
  /** The criterion and EDF against a common λ at those weights. */
  readonly path: { criterion: number[]; edf: number[] }
}

export type ExpectileRunResult = { readonly layout: Layout; readonly models: TrainedModel[] }

const asymmetric = (y: readonly number[], eta: ArrayLike<number>, tau: number) =>
  y.map((v, i) => (v < (eta[i] ?? 0) ? 1 - tau : tau))

/**
 * LAWS for one τ: weighted fits (λ re-chosen at each pass unless fixed) whose weights |τ − 1[y < η]| come from the
 * last pass, until no weight changes.
 */
function laws(spec: ModelSpec, tau: number, steps: number) {
  const y = spec.y
  let mean = 0
  for (const v of y) mean += v / y.length
  let weights = asymmetric(y, new Array<number>(y.length).fill(mean), tau)
  let sp: number[] | undefined
  const passes: { beta: number[]; logLambda: number[]; criterion: number; scale: number; weights: number[] }[] = []
  let converged = false
  for (let pass = 0; pass < steps && !converged; pass++) {
    const problem = problemOf(spec, weights)
    const nPen = problem.structure.blocks.length
    const hyper =
      spec.smoothing === 'fixed' || nPen === 0
        ? hyperOf(spec, new Array<number>(nPen).fill(spec.lambda))
        : { ...hyperOf(spec), ...(sp === undefined ? {} : { sp }) }
    const { state } = fitGam(problem, hyper)
    sp = state.logLambda.map(Math.exp)
    passes.push({
      beta: state.beta,
      logLambda: state.logLambda,
      criterion: state.criterion,
      scale: state.scale,
      weights,
    })
    const next = asymmetric(y, state.eta, tau)
    converged = next.every((w, i) => w === weights[i])
    weights = next
  }
  return { passes, converged }
}

/** The two expectile GAMs of a band (or the family GAM), each by the requested method, with paths over λ. */
export function expectileRun(input: ExpectileRunInput, progress: (share: number) => void): ExpectileRunResult {
  const { spec, request } = input
  const base = problemOf(spec)
  const layout = layoutOf(base, [input.grid])
  if (input.taus.length === 0) {
    const result = gamRun({ kind: 'gam', spec, requests: [request], grids: [input.grid] }, (s) => progress(0.7 * s))
    const hyper = hyperOf(spec, result.lambdas)
    const path = smoothingPath(base, hyper, input.logLambdas, criterionOf(spec.smoothing, spec.family))
    const run = result.runs[0]
    if (run === undefined) throw new Error('expectile: the family GAM did not run')
    return {
      layout,
      models: [
        {
          tau: null,
          run,
          below: run.betas.map((b) => shareBelow(spec.y, rowsTimes(base.design.X, b))),
          best: result.optimum.objective,
          lambdas: result.lambdas,
          criterion: result.criterion,
          scale: result.scale,
          weights: Array.from(base.prior),
          path,
        },
      ],
    }
  }
  const models = input.taus.map((tau, q) => {
    const fit = laws(spec, tau, request.method === 'p-irls' ? request.steps : 60)
    const last = fit.passes[fit.passes.length - 1]
    if (last === undefined) throw new Error('expectile: no LAWS pass ran')
    const S = assemblePenalty(base.structure, last.logLambda)
    const objective = objectiveOf(base, S, expectileTerm(tau))
    const start = flatStart(base, spec.y.reduce((s, v) => s + v, 0) / spec.y.length)
    // The weighted problem at the optimum: its curvature is J_τ's there, and its paths are the edge's.
    const weights = asymmetric(spec.y, rowsTimes(base.design.X, last.beta), tau)
    const weighted = problemOf(spec, weights)
    const hyper = hyperOf(spec, last.logLambda.map(Math.exp))
    const optimumState = fitGam(weighted, hyper).state
    const { curvature } = curvatureAt(weighted, optimumState, S)
    const ownIterates: Iterate[] = [
      { beta: start, stepSize: Number.NaN, converged: false },
      ...fit.passes.map((p, i) => ({
        beta: p.beta,
        stepSize: Number.NaN,
        converged: fit.converged && i === fit.passes.length - 1,
      })),
    ]
    const run = runOne({ problem: base, hyper, objective, start, curvature, ownIterates }, request, q)
    const value = flatObjective((b: Value) => objective(b), start)
    const best = Math.min(value.value(Float64Array.from(last.beta)), ...run.objective)
    const path = smoothingPath(weighted, hyper, input.logLambdas, criterionOf(spec.smoothing, 'gaussian'))
    progress((q + 1) / input.taus.length)
    return {
      tau,
      run,
      below: run.betas.map((b) => shareBelow(spec.y, rowsTimes(base.design.X, b))),
      best,
      lambdas: last.logLambda.map(Math.exp),
      criterion: last.criterion,
      scale: last.scale,
      weights,
      path,
    }
  })
  return { layout, models }
}

const shareBelow = (y: readonly number[], eta: readonly number[]) =>
  y.reduce((s, v, i) => s + (v < (eta[i] ?? 0) ? 1 : 0), 0) / y.length

export type ShowcaseTask = GamRunInput | ProfileInput | ExpectileRunInput
export type ProfileResult = { criterion: number[]; edf: number[] }

/** The worker's answer to a task. */
export function runTask(
  task: ShowcaseTask,
  progress: (share: number) => void,
): GamRunResult | ProfileResult | ExpectileRunResult {
  switch (task.kind) {
    case 'gam':
      return gamRun(task, progress)
    case 'profile':
      return profileRun(task)
    default:
      return expectileRun(task, progress)
  }
}

// ── On the page: the model at any iteration, from a run's layout ─────────────────────────────────────────────────

/** P(|Z| < 2): the level of a ± 2 se band. */
const TWO_SE = 0.9544997361036416

/** The design columns of a term. */
export const columnsOf = (term: { readonly offset: number; readonly width: number }): number[] =>
  Array.from({ length: term.width }, (_, i) => term.offset + i)

/** The fit context (covariances, EDF per coefficient) of the model at coefficients β. */
export const contextAt = (
  problem: GamProblem,
  beta: readonly number[],
  logLambda: readonly number[],
  scale: number,
): GamFitContext => fitContext(problem, stateAt(problem, beta, logLambda, scale))

/** The sum of some columns of a design `[m, p]` times their coefficients, with its ± 2 se band from the context. */
export function effectBand(
  ctx: GamFitContext,
  X: Float64Array,
  columns: readonly number[],
): { fit: number[]; lower: number[]; upper: number[] } {
  const m = X.length / ctx.problem.design.p
  const b = bandFromDesign(ctx, X, m, columns, { level: TWO_SE })
  return { fit: Array.from(b.fit), lower: Array.from(b.lower), upper: Array.from(b.upper) }
}

/** Each of some columns of a design `[m, p]` times its coefficient: a term's basis weighted by β. */
export function weightedColumns(
  X: Float64Array,
  p: number,
  columns: readonly number[],
  beta: readonly number[],
): number[][] {
  const m = X.length / p
  return columns.map((c) => Array.from({ length: m }, (_, i) => (X[i * p + c] ?? 0) * (beta[c] ?? 0)))
}

/** A term's partial residuals at the data: the working residual z − η plus the term's value at each row. */
export function partialResiduals(ctx: GamFitContext, columns: readonly number[]): number[] {
  const { problem, eta, beta } = ctx
  const { z } = workingResponse(problem, eta)
  const { X, p, n } = problem.design
  return Array.from({ length: n }, (_, i) => {
    let f = 0
    for (const c of columns) f += (X[i * p + c] ?? 0) * (beta[c] ?? 0)
    return (z[i] ?? 0) - (eta[i] ?? 0) + f
  })
}
