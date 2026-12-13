/**
 * The GAM showcase on omai: additive data from a Gaussian, binomial, Poisson or gamma model with known effects
 * (`additiveData`), a term per feature (P-spline with an optional shape constraint, cyclic P-spline, thin plate,
 * linear or off), λ by REML, GCV/UBRE or fixed, and six fitters of the same penalised objective at that λ, iteration by
 * iteration: P-IRLS, backfitting, gradient descent, SGD, Adam and L-BFGS. The fits run in a worker
 * (`showcase.worker.ts`); the page rebuilds the model at the played iteration from the run's design (`contextAt`,
 * `effectBand`) and draws each term with its band, a basis weighted by its coefficients, the penalty, a slice of the mean,
 * the training traces and the smoothing criterion against λ.
 */
import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { assemblePenalty } from 'omai-engine/gam'
import { item, toFlat } from 'omai-engine/tensor'
import { band, cartesian, heatmap, lines, points } from 'omai-render/charts'
import { extentOf, type Figure, padRange, type Range } from 'omai-render/figure'
import { live, tex } from 'omai-render/maths'
import { workerStage } from 'omai-render/producer'
import {
  ControlPanel,
  DraggableLine,
  Equation,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  Toggle,
  useJob,
  usePlayback,
  useParams,
  useTokens,
  useHeldRange,
  Choice,
  Select,
} from 'omai-render/react'
import { slot } from '@lab/kit/plot/data'
import { formatValue } from '@lab/views/format'
import { type AdditiveData, additiveData, FAMILY_LINKS, type FamilyName, type LinkName } from './showcase-data'
import {
  columnsOf,
  contextAt,
  CRITERION_NAME,
  criterionOf,
  effectBand,
  type FitMethod,
  type GamRunInput,
  type GamRunResult,
  type ModelSpec,
  partialResiduals,
  type ProfileInput,
  type ProfileResult,
  problemFromLayout,
  rowsTimes,
  type RunRequest,
  type SmoothingChoice,
  type TermChoice,
  weightedColumns,
} from './showcase-fit'

const f3 = (v: number) =>
  !Number.isFinite(v) ? '—' : v !== 0 && Math.abs(v) < 1e-3 ? v.toExponential(2) : formatValue(Number(v.toPrecision(3)))
const GRID_X = Array.from({ length: 101 }, (_, i) => i / 100)
const FEATURES = [0, 1, 2] as const
const FEATURE_LABELS = ['x₁', 'x₂', 'x₃']
const SHAPE_NAMES = ['periodic', 'monotone', 'wiggly']
/** Rows along feature j with the others at ½: the partial effects and the response slice are drawn at them. */
const gridRows = (j: number) => GRID_X.map((x) => FEATURES.map((c) => (c === j ? x : 0.5)))
const GRIDS = FEATURES.map(gridRows)

const FAMILIES: { value: FamilyName; label: string }[] = [
  { value: 'gaussian', label: 'Gaussian' },
  { value: 'binomial', label: 'binomial' },
  { value: 'poisson', label: 'Poisson' },
  { value: 'gamma', label: 'gamma' },
]

type Basis = TermChoice['basis'] | 'off'
type Shape = NonNullable<TermChoice['shape']> | 'none'
const BASES: { value: Basis; label: string }[] = [
  { value: 'ps', label: 'P-spline' },
  { value: 'cc', label: 'cyclic P-spline' },
  { value: 'tp', label: 'thin plate' },
  { value: 'linear', label: 'linear' },
  { value: 'off', label: 'off' },
]
const SHAPES: Shape[] = ['none', 'increasing', 'decreasing', 'convex', 'concave']
// Degree and penalty order in one choice, so each term's controls fit one line.
const SPLINES = [1, 2, 3, 4].flatMap((d) =>
  [1, 2, 3].map((o) => ({ value: `${d}-${o}`, label: `degree ${d}, order ${o}` })),
)

const METHODS: { value: FitMethod; label: string }[] = [
  { value: 'p-irls', label: 'P-IRLS' },
  { value: 'backfitting', label: 'backfitting' },
  { value: 'gradient-descent', label: 'gradient descent' },
  { value: 'sgd', label: 'SGD' },
  { value: 'adam', label: 'Adam' },
  { value: 'lbfgs', label: 'L-BFGS' },
]
const METHOD_LABEL = Object.fromEntries(METHODS.map((m) => [m.value, m.label])) as Record<FitMethod, string>
// Palette slot per method (an entity), fixed so a method keeps its colour when it is the compared one.
const METHOD_SLOT: Record<FitMethod, number> = {
  'p-irls': 0,
  backfitting: 1,
  'gradient-descent': 2,
  sgd: 3,
  adam: 4,
  lbfgs: 5,
}
const SMOOTHING: { value: SmoothingChoice; label: string }[] = [
  { value: 'reml', label: 'REML' },
  { value: 'gcv', label: 'GCV / UBRE' },
  { value: 'fixed', label: 'fixed λ' },
]
// The criterion profile over a common log₁₀ λ.
const PROFILE_LOG10 = Array.from({ length: 41 }, (_, i) => -4 + i / 4)
const PROFILE_LN = PROFILE_LOG10.map((v) => v * Math.LN10)
const STEP_LADDER = [20, 50, 100, 200, 500, 1000, 2000]

const createWorker = () => new Worker(new URL('./showcase.worker.ts', import.meta.url), { type: 'module' })

/** Keep the last finished value while a new one runs. */
function useLastResult<R>(result: R | undefined, initial: R): R {
  const [held, setHeld] = useState(initial)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

/** One feature's panel: the true effect, and the fitted effect with its band and partial residuals when it is on. */
type Effect = {
  on: boolean
  truth: number[]
  fit: { fit: number[]; lower: number[]; upper: number[] } | null
  residuals: number[] | null
  xs: number[] | null
}

/** A run as it landed: the worker's result with the data and spec it was computed for. */
type Landed = { run: GamRunResult; data: AdditiveData; spec: ModelSpec; constrained: boolean }
/** A criterion profile as it landed, with the criterion and data it is of. */
type ProfileLanded = { profile: ProfileResult; criterion: string; dataKey: string }

/** A patch of one parameter, for keys chosen at run time (a term row's fields). */
function patchOf<K extends keyof typeof DEFAULTS>(key: K, value: (typeof DEFAULTS)[K]): Partial<typeof DEFAULTS> {
  const patch: Partial<typeof DEFAULTS> = {}
  patch[key] = value
  return patch
}

/** The term of feature j from its controls, or null when the feature is off. */
function choiceOf(j: number, basis: Basis, k: number, spline: string, shape: Shape): TermChoice | null {
  if (basis === 'off') return null
  if (basis !== 'ps') return { feature: j, basis, k }
  const [degree, order] = spline.split('-').map(Number)
  return { feature: j, basis, k, degree, order, ...(shape === 'none' ? {} : { shape }) }
}

const DEFAULTS = {
  family: 'gaussian' as FamilyName,
  link: 'identity' as LinkName,
  noise: 0.4,
  cv: 0.3,
  n: 300,
  seed: 1,
  basis1: 'cc' as Basis,
  k1: 10,
  spline1: '3-2',
  shape1: 'none' as Shape,
  basis2: 'ps' as Basis,
  k2: 10,
  spline2: '3-2',
  shape2: 'none' as Shape,
  basis3: 'ps' as Basis,
  k3: 20,
  spline3: '3-2',
  shape3: 'none' as Shape,
  smoothing: 'reml' as SmoothingChoice,
  logLambda: 0,
  method: 'adam' as FitMethod,
  steps: 500,
  gdScale: 1,
  sgdScale: 0.5,
  batch: 32,
  logRate: -1.3,
  memory: 10,
  compare: 'p-irls' as FitMethod | 'none',
  term: 2,
  trace: 'gap' as 'gap' | 'grad',
  residuals: true as boolean,
}

export function GamShowcase() {
  const t = useTokens()
  const { values: v, set } = useParams(DEFAULTS)

  // ── Data: drawn on the page (cheap); its truth gives the true effects. ───────────────────────────────────────────
  const { family, link, n, seed } = v
  const noise = family === 'gamma' ? v.cv : v.noise
  const dataKey = `${family}|${link}|${n}|${noise}|${seed}`
  const data = useMemo(
    () => additiveData(seed, { family, link, n, noise }),
    // eslint-disable-next-line react-hooks/exhaustive-deps -- keyed by value
    [dataKey],
  )

  // ── The model: one term per feature that is on. ──────────────────────────────────────────────────────────────────
  const choices = [
    choiceOf(0, v.basis1, v.k1, v.spline1, v.shape1),
    choiceOf(1, v.basis2, v.k2, v.spline2, v.shape2),
    choiceOf(2, v.basis3, v.k3, v.spline3, v.shape3),
  ]
  const termsKey = JSON.stringify(choices)
  const terms = useMemo(
    () => choices.filter((c): c is TermChoice => c !== null),
    // eslint-disable-next-line react-hooks/exhaustive-deps -- keyed by value
    [termsKey],
  )
  const constrained = terms.some((c) => c.shape !== undefined)
  const fixed = v.smoothing === 'fixed'
  const lambda = 10 ** v.logLambda
  const spec = useMemo(
    (): ModelSpec => ({ rows: data.rows, y: data.y, terms, family, link, smoothing: v.smoothing, lambda }),
    // eslint-disable-next-line react-hooks/exhaustive-deps -- λ matters only when fixed
    [data, terms, v.smoothing, fixed ? lambda : 0],
  )

  // ── Training requests: the chosen method and the compared one (P-IRLS alone under a shape constraint). ─────────
  const method: FitMethod = constrained ? 'p-irls' : v.method
  const compare = constrained || v.compare === 'none' || v.compare === method ? null : v.compare
  const requests = useMemo((): RunRequest[] => {
    const main: RunRequest =
      method === 'gradient-descent'
        ? { method, steps: v.steps, stepScale: v.gdScale }
        : method === 'sgd'
          ? { method, steps: v.steps, stepScale: v.sgdScale, batch: v.batch }
          : method === 'adam'
            ? { method, steps: v.steps, learningRate: 10 ** v.logRate }
            : method === 'lbfgs'
              ? { method, steps: v.steps, memory: v.memory }
              : { method, steps: v.steps }
    return compare ? [main, { method: compare, steps: v.steps }] : [main]
  }, [method, compare, v.steps, v.gdScale, v.sgdScale, v.batch, v.logRate, v.memory])

  // ── The run, in a worker: λ by the criterion, then every requested fitter at that λ. ─────────────────────────────
  const runStages = useMemo(
    () => [
      workerStage<unknown, GamRunResult>({
        name: 'fitting',
        createWorker,
        input: (): GamRunInput => ({ kind: 'gam', spec, requests, grids: GRIDS }),
      }),
      { name: 'landing', run: (run: GamRunResult): Landed => ({ run, data, spec, constrained }) },
    ],
    [spec, requests, data, constrained],
  )
  const runJob = useJob<Landed>({ stages: runStages, inputs: [runStages] })
  const landed = useLastResult<Landed | null>(runJob.phase === 'done' ? runJob.result : undefined, null)

  // The criterion against one common λ, also in the worker (independent of λ and of the training).
  const criterion = criterionOf(v.smoothing, family)
  const profileStages = useMemo(
    () => [
      workerStage<unknown, ProfileResult>({
        name: 'profiling',
        createWorker,
        input: (): ProfileInput => ({
          kind: 'profile',
          spec: { ...spec, smoothing: criterion === 'reml' ? 'reml' : 'gcv' },
          logLambdas: PROFILE_LN,
        }),
      }),
      { name: 'landing', run: (profile: ProfileResult): ProfileLanded => ({ profile, criterion, dataKey }) },
    ],
    // eslint-disable-next-line react-hooks/exhaustive-deps -- the profile ignores λ and the training
    [data, terms, criterion],
  )
  const profileJob = useJob<ProfileLanded>({ stages: profileStages, inputs: [profileStages] })
  const profile = useLastResult<ProfileLanded | null>(profileJob.phase === 'done' ? profileJob.result : undefined, null)

  // ── The played iteration: opens at 0; a new run that lands while the last one sat at its end opens at its end. ──
  const main = landed?.run.runs[0]
  const count = Math.max(1, main?.betas.length ?? 1)
  const playback = usePlayback(count, { fps: 60 })
  const { pause, seek } = playback
  const atEnd = useRef(false)
  atEnd.current = landed !== null && playback.frame >= count - 1 && count > 1
  const lastLanded = useRef<Landed | null>(null)
  useEffect(() => {
    if (landed === lastLanded.current) return
    const keepEnd = atEnd.current && lastLanded.current !== null
    lastLanded.current = landed
    pause()
    seek(keepEnd ? count - 1 : 0)
  }, [landed, count, pause, seek])
  const k = Math.min(playback.frame, count - 1)

  // ── The model at the played iteration, rebuilt from the run's design. ────────────────────────────────────────────
  const model = useMemo(() => {
    if (!landed) return null
    const { layout } = landed.run
    const problem = problemFromLayout(layout, landed.data.y, landed.spec.family, landed.spec.link)
    const logLambda = landed.run.lambdas.map(Math.log)
    const S = assemblePenalty(layout.structure, logLambda)
    return { problem, layout, logLambda, S }
  }, [landed])
  const beta = main?.betas[k]
  const ctx = useMemo(() => {
    if (!model || !landed || !beta) return null
    try {
      return contextAt(model.problem, beta, model.logLambda, landed.run.scale)
    } catch {
      return null
    }
  }, [model, landed, beta])

  // Per feature: the fitted effect with ± 2 se, partial residuals, and the true effect centred as the fit is.
  const shown = landed?.data ?? data
  const effects = useMemo(
    () =>
      FEATURES.map((j): Effect => {
        const truth = shown.truth.partial(j, GRID_X)
        const at = model ? model.layout.terms.findIndex((term) => term.feature === j) : -1
        const term = model?.layout.terms[at]
        const grid = model?.layout.grids[j]
        if (!ctx || !term || !grid) return { on: at >= 0, truth, fit: null, residuals: null, xs: null }
        const cols = columnsOf(term)
        return {
          on: true,
          truth,
          fit: effectBand(ctx, grid, cols),
          residuals: partialResiduals(ctx, cols),
          xs: shown.rows.map((r) => r[j] ?? 0),
        }
      }),
    [ctx, model, shown],
  )

  // The chosen feature's basis columns weighted by β, their sum, and its penalty block.
  const j = v.term
  const basis = useMemo(() => {
    if (!model || !beta) return null
    const at = model.layout.terms.findIndex((term) => term.feature === j)
    const term = model.layout.terms[at]
    const grid = model.layout.grids[j]
    if (!term || !grid || !term.smooth) return null
    const cols = columnsOf(term)
    const weighted = weightedColumns(grid, model.layout.p, cols, beta)
    const sum = GRID_X.map((_, i) => weighted.reduce((a, c) => a + (c[i] ?? 0), 0))
    const block = model.layout.structure.blocks.find((b) => b.term === at)
    const size = block?.size ?? 0
    const penalty = Array.from({ length: size }, (_, r) =>
      Array.from({ length: size }, (_, c) => block?.matrix[r * size + c] ?? 0),
    )
    return { weighted, sum, penalty, size }
  }, [model, beta, j])

  // The response scale along feature j, the others at ½: the fit at this iteration and the truth.
  const sliceTruth = useMemo(() => shown.truth.mean(GRIDS[j] ?? []), [shown, j])
  const sliceFit = useMemo(() => {
    const grid = model?.layout.grids[j]
    if (!model || !beta || !grid) return null
    return Array.from(toFlat(model.problem.link.inverse(rowsTimes(grid, beta))))
  }, [model, beta, j])

  // The training traces: J − J* (floored at 10⁻¹⁶) or ‖∇J‖ against the iteration.
  const traces = useMemo(() => {
    if (!landed) return []
    const best = landed.run.optimum.objective
    return landed.run.runs
      .filter((r) => r.betas.length > 0)
      .map((r) => ({
        method: r.method,
        x: r.objective.map((_, i) => i),
        y:
          v.trace === 'gap'
            ? r.objective.map((o) => Math.max(o - best, 1e-16))
            : r.gradNorm.map((g) => Math.max(g, 1e-16)),
      }))
  }, [landed, v.trace])

  // ── Numbers at the played iteration. ─────────────────────────────────────────────────────────────────────────────
  const J = main?.objective[k] ?? Number.NaN
  const best = landed?.run.optimum.objective ?? Number.NaN
  const deviance = ctx?.deviance ?? Number.NaN
  const penalty = useMemo(() => {
    if (!model || !beta) return Number.NaN
    const p = model.layout.p
    let q = 0
    for (let a = 0; a < p; a++)
      for (let b = 0; b < p; b++) q += (beta[a] ?? 0) * (model.S[a * p + b] ?? 0) * (beta[b] ?? 0)
    return q
  }, [model, beta])
  const termEdf = useMemo(
    () =>
      model && ctx ? model.layout.terms.map((term) => columnsOf(term).reduce((a, c) => a + (ctx.edf[c] ?? 0), 0)) : [],
    [model, ctx],
  )
  const aic = useMemo(() => {
    if (!ctx || !landed) return Number.NaN
    const ll = item(ctx.problem.family.logLikelihood(ctx.problem.y, ctx.mu, ctx.scale, ctx.problem.prior))
    return -2 * ll + 2 * (ctx.edfTotal + (ctx.scaleEstimated ? 1 : 0))
  }, [ctx, landed])
  const nObs = landed?.data.y.length ?? n
  const intercept = beta?.[0] ?? 0
  const etaTex = model?.layout.terms.length
    ? model.layout.terms.map((term) => `f_${term.feature + 1}(x_${term.feature + 1})`).join(' + ')
    : '0'
  const firstConverged = main?.converged ?? -1
  const status =
    main?.diverged && k === count - 1 ? 'diverged' : firstConverged >= 0 && k >= firstConverged ? 'yes' : 'no'
  const running = runJob.phase === 'running' || profileJob.phase === 'running'
  const errorOf = (e: unknown) => (e instanceof Error ? e.message : String(e))
  const error =
    runJob.phase === 'error' ? errorOf(runJob.error) : profileJob.phase === 'error' ? errorOf(profileJob.error) : null

  // ── Charts. ──────────────────────────────────────────────────────────────────────────────────────────────────────
  const effectRange = useHeldRange(
    padRange(
      extentOf(effects.flatMap((e) => [...e.truth, ...(e.fit ? [...e.fit.lower, ...e.fit.upper] : [])])) ?? [-1, 1],
      0.08,
    ),
    dataKey,
  )
  const buildEffect = (q: number) => (fig: Figure) => {
    const e = effects[q]
    const colour = slot(t, q)
    return cartesian(
      e
        ? [
            ...(e.fit && v.residuals && e.residuals && e.xs
              ? [
                  points([
                    { name: 'partial residuals', x: e.xs, y: e.residuals, colour: t.muted, size: 3, opacity: 0.45 },
                  ]),
                ]
              : []),
            ...(e.fit
              ? [band([{ name: '± 2 se', x: GRID_X, lower: e.fit.lower, upper: e.fit.upper, colour, opacity: 0.2 }])]
              : []),
            lines([
              { name: 'true effect', x: GRID_X, y: e.truth, colour: t.fg, dash: 'dashed' as const },
              ...(e.fit
                ? [{ name: 'fitted effect', x: GRID_X, y: e.fit.fit, colour, opacity: running ? 0.5 : 1 }]
                : []),
            ]),
          ]
        : [],
      {
        figure: fig,
        legend: q === 0,
        title: `${FEATURE_LABELS[q]}: ${SHAPE_NAMES[q]}${e?.on ? '' : ' (off)'}`,
        x: { label: FEATURE_LABELS[q] ?? '', limits: [0, 1] },
        y: { label: 'fⱼ (link scale)', limits: effectRange },
      },
    )
  }

  const basisRange = useHeldRange(
    padRange(extentOf([...(basis?.weighted.flat() ?? []), ...(basis?.sum ?? [])]) ?? [-1, 1], 0.06),
    `${dataKey}|${j}|${termsKey}`,
  )
  const buildBasis = useCallback(
    (fig: Figure) =>
      cartesian(
        basis
          ? [
              lines([
                ...basis.weighted.map((c, i) => ({
                  name: `column ${i + 1}`,
                  x: GRID_X,
                  y: c,
                  colour: slot(t, j),
                  width: 1,
                  opacity: 0.7,
                })),
                { name: 'sum: fⱼ', x: GRID_X, y: basis.sum, colour: t.fg, width: 2.5 },
              ]),
            ]
          : [],
        {
          figure: fig,
          legend: false,
          title: basis
            ? `${FEATURE_LABELS[j]}: basis columns × β at iteration ${k}${k === 0 ? ' (flat start: press play)' : ''}`
            : `basis of ${FEATURE_LABELS[j]}: not a smooth`,
          x: { label: FEATURE_LABELS[j] ?? '', limits: [0, 1] },
          y: { label: 'basis value', limits: basisRange },
        },
      ),
    [basis, basisRange, j, k, t],
  )

  const buildPenalty = useCallback(
    (fig: Figure) => {
      if (!basis || basis.size === 0) return cartesian([], { figure: fig, title: 'penalty S' })
      const index = Array.from({ length: basis.size }, (_, i) => i + 1)
      const top = Math.max(...basis.penalty.flat().map(Math.abs), 1e-12)
      return cartesian(
        [heatmap(basis.penalty, { x: index, y: index, centre: 0, range: [-top, top], smooth: 'cells', label: 'S' })],
        {
          figure: fig,
          title: `penalty S of ${FEATURE_LABELS[j]} (centred basis)`,
          x: { label: 'column' },
          y: { label: 'row' },
        },
      )
    },
    [basis, j],
  )

  const sliceRange = useHeldRange(
    padRange(extentOf([...shown.y, ...sliceTruth, ...(sliceFit ?? [])].filter(Number.isFinite)) ?? [0, 1], 0.05),
    `${dataKey}|${j}`,
  )
  const buildSlice = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([
            { name: 'data', x: shown.rows.map((r) => r[j] ?? 0), y: shown.y, colour: t.muted, size: 3, opacity: 0.5 },
          ]),
          lines([
            { name: 'true mean', x: GRID_X, y: sliceTruth, colour: t.fg, dash: 'dashed' as const },
            ...(sliceFit
              ? [{ name: 'fitted mean', x: GRID_X, y: sliceFit, colour: slot(t, j), opacity: running ? 0.5 : 1 }]
              : []),
          ]),
        ],
        {
          figure: fig,
          legend: false,
          title: 'response scale',
          x: { label: `${FEATURE_LABELS[j]} (others at ½)`, limits: [0, 1] },
          y: { label: 'y and μ', limits: sliceRange },
        },
      ),
    [shown, j, sliceTruth, sliceFit, sliceRange, running, t],
  )

  const traceTop = Math.max(100, ...traces.flatMap((tr) => tr.y).filter(Number.isFinite))
  const traceRange: Range = [v.trace === 'gap' ? 1e-16 : 1e-12, 10 ** Math.ceil(Math.log10(traceTop))]
  const buildTrace = useCallback(
    (fig: Figure) => {
      const first = traces[0]
      const at = first ? Math.min(k, first.y.length - 1) : -1
      return cartesian(
        [
          ...(traces.length
            ? [
                lines(
                  traces.map((tr) => ({
                    name: METHOD_LABEL[tr.method],
                    x: tr.x,
                    y: tr.y,
                    colour: slot(t, METHOD_SLOT[tr.method]),
                    markers: tr.x.length <= 60,
                    opacity: running ? 0.5 : 1,
                  })),
                ),
              ]
            : []),
          ...(first && at >= 0
            ? [
                points([
                  {
                    name: 'this iteration',
                    x: [at],
                    y: [first.y[at] ?? Number.NaN],
                    colour: t.fg,
                    symbol: 'diamond',
                    size: 10,
                  },
                ]),
              ]
            : []),
        ],
        {
          figure: fig,
          title: 'training trace',
          x: { label: 'iteration', limits: [0, Math.max(1, count - 1, ...traces.map((tr) => tr.x.length - 1))] },
          y: { label: v.trace === 'gap' ? 'J − J*' : '‖∇J‖', scale: 'log', limits: traceRange },
        },
      )
    },
    // eslint-disable-next-line react-hooks/exhaustive-deps -- traceRange follows traces
    [traces, k, count, v.trace, running, t, traceRange[1]],
  )

  // The criterion against a common λ, with the fixed λ's handle or each selected λ marked.
  const profileFresh = profile && profile.dataKey === dataKey ? profile : null
  const critValues = profileFresh?.profile.criterion ?? []
  const critRange = useHeldRange(
    padRange(extentOf(critValues.filter(Number.isFinite)) ?? [0, 1], 0.08),
    `${dataKey}|${termsKey}|${criterion}`,
  )
  const lambdaMarks = useMemo(
    () =>
      landed && model && !fixed
        ? landed.run.lambdas.map((l, q) => {
            const block = model.layout.structure.blocks[q]
            const term = block ? model.layout.terms[block.term] : undefined
            return { at: Math.log10(l), label: `λ${(term?.feature ?? q) + 1}` }
          })
        : [],
    [landed, model, fixed],
  )
  const buildCriterion = useCallback(
    (fig: Figure) => {
      const inside = lambdaMarks.filter((m) => m.at >= -4 && m.at <= 6)
      return cartesian(
        [
          ...(critValues.length
            ? [lines([{ name: CRITERION_NAME[criterion], x: PROFILE_LOG10, y: critValues, colour: t.tab6 }])]
            : []),
          ...(inside.length
            ? [
                lines(
                  inside.map((m) => ({
                    name: m.label,
                    x: [m.at, m.at],
                    y: [critRange[0], critRange[1]],
                    colour: t.muted,
                    dash: 'dashed' as const,
                  })),
                ),
                points([
                  {
                    name: 'selected λ',
                    x: inside.map((m) => m.at),
                    y: inside.map(() => critRange[1]),
                    labels: inside.map((m) => m.label),
                    labelPosition: 'bottom' as const,
                    symbol: 'none',
                  },
                ]),
              ]
            : []),
        ],
        {
          figure: fig,
          legend: false,
          title: `${CRITERION_NAME[criterion]} against a common λ`,
          x: { label: 'log₁₀ λ (every smooth)', limits: [-4, 6] },
          y: { label: CRITERION_NAME[criterion], limits: critRange },
        },
      )
    },
    [critValues, criterion, critRange, lambdaMarks, t],
  )

  // ── Controls, equation, readouts. ────────────────────────────────────────────────────────────────────────────────
  const termRow = (q: 0 | 1 | 2) => {
    const keys = [
      { basis: 'basis1', k: 'k1', spline: 'spline1', shape: 'shape1' },
      { basis: 'basis2', k: 'k2', spline: 'spline2', shape: 'shape2' },
      { basis: 'basis3', k: 'k3', spline: 'spline3', shape: 'shape3' },
    ] as const
    const key = keys[q]
    const b = v[key.basis]
    return (
      <ControlPanel key={q} title={`2 · ${FEATURE_LABELS[q]} (${SHAPE_NAMES[q]})`} columns={4}>
        <Select label="basis" value={b} options={BASES} onChange={(x) => set(patchOf(key.basis, x))} />
        {b !== 'off' && b !== 'linear' && (
          <NumberField
            label="basis size k"
            value={v[key.k]}
            onChange={(x) => set(patchOf(key.k, x))}
            min={4}
            max={30}
            integer
          />
        )}
        {b === 'ps' && (
          <Select
            label="degree, penalty order"
            value={v[key.spline]}
            options={SPLINES}
            onChange={(x) => set(patchOf(key.spline, x))}
          />
        )}
        {b === 'ps' && (
          <Select label="shape" value={v[key.shape]} options={SHAPES} onChange={(x) => set(patchOf(key.shape, x))} />
        )}
      </ControlPanel>
    )
  }

  const lambdaText = landed ? landed.run.lambdas.map((l) => f3(l)).join(', ') : '—'
  const run = landed?.run
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="An interactive GAM: terms, links and training methods"
      purpose="Every fitter minimises the same penalised deviance at the same λ, so they reach one model; the basis, the penalty and the link fix what that model is, and the method only fixes how fast it is reached."
      playback={playback}
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · data" columns={4}>
            <Select
              label="family"
              value={family}
              options={FAMILIES}
              onChange={(f) => set({ family: f, link: FAMILY_LINKS[f][0] ?? 'identity' })}
            />
            <Select label="link" value={link} options={[...FAMILY_LINKS[family]]} onChange={(l) => set({ link: l })} />
            {family === 'gaussian' && (
              <NumberField
                label="noise sd"
                value={v.noise}
                onChange={(x) => set({ noise: x })}
                min={0.05}
                max={1.5}
                step={0.05}
              />
            )}
            {family === 'gamma' && (
              <NumberField
                label="coefficient of variation"
                value={v.cv}
                onChange={(x) => set({ cv: x })}
                min={0.05}
                max={1}
                step={0.05}
              />
            )}
            <NumberField label="n" value={n} onChange={(x) => set({ n: x })} min={50} max={1000} step={10} integer />
            <NumberField label="seed" value={seed} onChange={(x) => set({ seed: x })} min={1} max={20} integer />
          </ControlPanel>
          {termRow(0)}
          {termRow(1)}
          {termRow(2)}
          <ControlPanel title="3 · smoothing" columns={2}>
            <Choice
              label="λ chosen by"
              value={v.smoothing}
              options={SMOOTHING}
              onChange={(x) => set({ smoothing: x })}
            />
            {fixed && (
              <NumberField
                label="log₁₀ λ (every smooth)"
                value={v.logLambda}
                onChange={(x) => set({ logLambda: x })}
                min={-4}
                max={6}
                step={0.1}
              />
            )}
          </ControlPanel>
          <ControlPanel title="4 · training" columns={4}>
            <Select
              label="method"
              value={v.method}
              options={METHODS}
              onChange={(x) => set({ method: x })}
              disabled={constrained}
            />
            <NumberField
              label="max iterations"
              value={v.steps}
              onChange={(x) => set({ steps: x })}
              min={1}
              max={5000}
              integer
              ladder={STEP_LADDER}
            />
            {method === 'gradient-descent' && (
              <NumberField
                label="step size × L"
                value={v.gdScale}
                onChange={(x) => set({ gdScale: x })}
                min={0.1}
                max={2.4}
                step={0.05}
              />
            )}
            {method === 'sgd' && (
              <NumberField
                label="batch size"
                value={v.batch}
                onChange={(x) => set({ batch: x })}
                min={1}
                max={1000}
                integer
                ladder={[8, 16, 32, 64, 128]}
              />
            )}
            {method === 'sgd' && (
              <NumberField
                label="step size × L"
                value={v.sgdScale}
                onChange={(x) => set({ sgdScale: x })}
                min={0.05}
                max={2.4}
                step={0.05}
              />
            )}
            {method === 'adam' && (
              <NumberField
                label="log₁₀ learning rate"
                value={v.logRate}
                onChange={(x) => set({ logRate: x })}
                min={-3}
                max={0}
                step={0.05}
              />
            )}
            {method === 'lbfgs' && (
              <NumberField
                label="memory m"
                value={v.memory}
                onChange={(x) => set({ memory: x })}
                min={1}
                max={50}
                integer
                ladder={[3, 5, 10, 20]}
              />
            )}
            <Select
              label="compare with"
              value={v.compare}
              options={[{ value: 'none' as const, label: 'none' }, ...METHODS]}
              onChange={(x) => set({ compare: x })}
              disabled={constrained}
            />
          </ControlPanel>
          <ControlPanel title="5 · view" columns={3}>
            <Select
              label="basis and slice of"
              value={v.term}
              options={FEATURES.map((q) => ({ value: q, label: FEATURE_LABELS[q] ?? '' }))}
              onChange={(x) => set({ term: x })}
            />
            <Choice
              label="trace"
              value={v.trace}
              options={[
                { value: 'gap', label: 'J − J*' },
                { value: 'grad', label: '‖∇J‖' },
              ]}
              onChange={(x) => set({ trace: x })}
            />
            <Toggle label="partial residuals" value={v.residuals} onChange={(x) => set({ residuals: x })} />
          </ControlPanel>
          <ControlPanel title="iterations" columns={1}>
            <Player controller={playback} stamp={(f) => `iteration ${f}`} />
          </ControlPanel>
        </div>
      }
      readouts={[
        { label: 'J', value: f3(J) },
        { label: 'J − J*', value: f3(J - best) },
        { label: '‖∇J‖', value: f3(main?.gradNorm[k] ?? Number.NaN) },
        {
          label: 'deviance explained',
          value: run && ctx ? `${(100 * (1 - deviance / run.nullDeviance)).toFixed(1)}%` : '—',
        },
        { label: 'EDF per term', value: termEdf.length ? termEdf.map((e) => f3(e)).join(', ') : '—' },
        ...(main && Number.isFinite(main.stepSize[k] ?? Number.NaN)
          ? [{ label: 'step size', value: f3(main.stepSize[k] ?? Number.NaN) }]
          : []),
        { label: 'λ per smooth', value: lambdaText },
        ...(run && !fixed ? [{ label: CRITERION_NAME[criterion], value: f3(run.criterion) }] : []),
        { label: 'AIC (conditional)', value: f3(aic) },
        { label: 'curvature L', value: run ? f3(run.curvature) : '—' },
        { label: 'condition number L/μ', value: run ? f3(run.condition) : '—' },
        { label: METHOD_LABEL[method], value: `${Math.max(0, count - 1)} iterations` },
        { label: 'converged', value: status },
        ...(firstConverged >= 0 ? [{ label: 'converged at', value: String(firstConverged) }] : []),
        ...(constrained ? [{ label: 'methods', value: 'P-IRLS only (shape constraint)' }] : []),
        ...(running ? [{ label: 'computing', value: 'in a worker…' }] : []),
        ...(error ? [{ label: 'error', value: error }] : []),
      ]}
      caption={`${data.description} Top: each term's partial effect at the played iteration with ± 2 se (the Bayesian covariance scale·(XᵀWX + S_λ)⁻¹ at that β, from omai-engine's fitContext), the partial residuals, and the true effect (ink, dashed) centred on the data as the fit is. Middle: the chosen feature's basis columns weighted by their coefficients at the played iteration (thin), whose sum is the term (ink), its penalty matrix on the centred basis, and the response scale along that feature with the others at ½. Bottom: the training trace of the chosen method and the compared one (at its default settings), and the ${CRITERION_NAME[criterion]} criterion for one common λ; with “fixed λ” drag the λ line on it. Every method starts from the flat start (the intercept at g(ȳ), every other coefficient 0) and minimises J at the same λ: P-IRLS and backfitting solve penalised least-squares problems exactly (gamAlgorithm, backfittingAlgorithm), the rest are omai-engine's gradient descent, SGD, Adam and L-BFGS on J by autodiff. Gradient descent and SGD step in units of 1/L for the curvature L of J at the optimum: above 2 they diverge, and when a λ is large J is badly conditioned (the condition number readout), so they crawl along the flat directions. A shape constraint is solved as a quadratic program inside P-IRLS, so it leaves P-IRLS as the only method. A thin-plate basis costs O(n³) to build.`}
    >
      <div className="flex flex-col gap-2">
        <Equation>
          {tex`\begin{aligned} g(\mu) &= ${live(intercept, { digits: 3 })} + ${etaTex}, \qquad f_j = B_j\beta_j \\ J(\beta) &= \tfrac{1}{2n}\Big[D(\beta) + \textstyle\sum_j \lambda_j\,\beta_j^\top S_j\beta_j\Big] = \tfrac{1}{${2 * nObs}}\big[${live(deviance, { digits: 4 })} + ${live(penalty, { digits: 3 })}\big] = ${live(J, { digits: 5, strong: true })} \end{aligned}`}
        </Equation>
        <div className="grid gap-2 md:grid-cols-3">
          {FEATURES.map((q) => (
            <div key={q} className="min-w-0">
              <ResponsiveChart aspect={240 / 210} build={buildEffect(q)} group="gam-showcase-effects" />
            </div>
          ))}
        </div>
        <div className="grid gap-2 md:grid-cols-[minmax(0,1.5fr)_minmax(0,1fr)_minmax(0,1.2fr)]">
          <ResponsiveChart aspect={1.5} build={buildBasis} />
          <ResponsiveChart aspect={1} build={buildPenalty} />
          <ResponsiveChart aspect={1.2} build={buildSlice} />
        </div>
        <div className="grid gap-2 md:grid-cols-[minmax(0,1.6fr)_minmax(0,1fr)]">
          <ResponsiveChart aspect={2.4} narrowAspect={1.6} build={buildTrace} />
          <ResponsiveChart
            aspect={1.5}
            narrowAspect={1.4}
            build={buildCriterion}
            overlay={
              fixed ? (
                <DraggableLine
                  axis="x"
                  value={v.logLambda}
                  onChange={(x) => set({ logLambda: Math.max(-4, Math.min(6, Math.round(x * 20) / 20)) })}
                  min={-4}
                  max={6}
                  step={0.05}
                  label="λ"
                />
              ) : undefined
            }
          />
        </div>
      </div>
    </FigureFrame>
  )
}
