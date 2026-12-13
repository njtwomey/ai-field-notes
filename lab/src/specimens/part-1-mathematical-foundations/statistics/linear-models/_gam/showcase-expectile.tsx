/**
 * The expectile showcase on omai: one feature with a response whose law is known (`curveData`: a sine and a bump with
 * heteroscedastic normal or skewed noise, Poisson counts, binary outcomes, gamma responses), a P-spline of chosen size,
 * degree and penalty order, λ by REML, GCV or fixed, and either two expectile GAMs at τ_lo and τ_hi (a band) or the
 * family's GAM of the mean. An expectile GAM minimises J_τ, the asymmetric squared loss plus the penalty: P-IRLS is LAWS
 * (weighted `fitGam` fits whose weights |τ − 1[y < η]| are refreshed until they stop changing), and gradient descent,
 * SGD, Adam and L-BFGS minimise J_τ directly. The fits run in a worker (`showcase.worker.ts`); the page draws the
 * played iteration, the criterion and the EDF against λ (drag λ there), the basis and the training traces.
 */
import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { families } from 'omai-engine/dists'
import { assemblePenalty } from 'omai-engine/gam'
import { toFlat } from 'omai-engine/tensor'
import { band, cartesian, lines, points } from 'omai-render/charts'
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
import { interpolateColours, sequentialRamp } from 'omai-render/theme'
import { slot } from '@lab/kit/plot/data'
import { formatValue } from '@lab/views/format'
import {
  CURVE_CASES,
  type CurveCase,
  type CurveData,
  curveData,
  FAMILY_LINKS,
  type FamilyName,
  type LinkName,
  type NoiseShape,
} from './showcase-data'
import {
  columnsOf,
  contextAt,
  CRITERION_NAME,
  criterionOf,
  effectBand,
  type ExpectileRunInput,
  type ExpectileRunResult,
  type FitMethod,
  type ModelSpec,
  problemFromLayout,
  rowsTimes,
  type RunRequest,
  type SmoothingChoice,
  type TrainedModel,
  weightedColumns,
} from './showcase-fit'

const f3 = (v: number) =>
  !Number.isFinite(v) ? '—' : v !== 0 && Math.abs(v) < 1e-3 ? v.toExponential(2) : formatValue(Number(v.toPrecision(3)))
const pct = (v: number) => (Number.isFinite(v) ? `${(100 * v).toFixed(1)}%` : '—')

// Inputs at which curves are drawn, and the λ grid of the criterion panels.
const GRID_X = Array.from({ length: 101 }, (_, i) => i / 100)
const GRID_ROWS = GRID_X.map((x) => [x])
const PATH_LOG10 = Array.from({ length: 61 }, (_, i) => -6 + i / 5)
const PATH_LN = PATH_LOG10.map((v) => v * Math.LN10)
const NO_TAUS: number[] = []

// The cases whose response is not continuous on the real line: a GLM with a link is their natural model.
const GLM = new Set<CurveCase>(['counts', 'binary', 'gamma'])
const CASES: { value: CurveCase; label: string }[] = [
  { value: 'sine', label: 'sine, noise spreads and pinches' },
  { value: 'skewed', label: 'bump, skewed noise' },
  { value: 'counts', label: 'Poisson counts' },
  { value: 'binary', label: 'binary outcomes' },
  { value: 'gamma', label: 'gamma responses' },
]
const FAMILY_LABEL: Record<FamilyName, string> = {
  gaussian: 'Gaussian',
  binomial: 'binomial',
  poisson: 'Poisson',
  gamma: 'gamma',
}
/** The fits offered for a case: its family with each of its links (the case's own link first), and a Gaussian smoother. */
const fitsOf = (which: CurveCase) => {
  const { family, link: own } = CURVE_CASES[which]
  const links = [own, ...FAMILY_LINKS[family].filter((l) => l !== own)]
  return [
    ...links.map((l) => ({ value: `${family}:${l}`, label: `${FAMILY_LABEL[family]}, ${l} link` })),
    { value: 'gaussian:identity', label: 'Gaussian, identity link' },
  ]
}
const naturalFit = (which: CurveCase) => `${CURVE_CASES[which].family}:${CURVE_CASES[which].link}`
const NOISE: { value: NoiseShape; label: string }[] = [
  { value: 'normal', label: 'normal (symmetric)' },
  { value: 'skewed', label: 'skewed (shifted log-normal)' },
]
type Method = Exclude<FitMethod, 'backfitting'>
const METHODS: { value: Method; label: string }[] = [
  { value: 'p-irls', label: 'P-IRLS (LAWS)' },
  { value: 'gradient-descent', label: 'gradient descent' },
  { value: 'sgd', label: 'SGD' },
  { value: 'adam', label: 'Adam' },
  { value: 'lbfgs', label: 'L-BFGS' },
]
const METHOD_LABEL = Object.fromEntries(METHODS.map((m) => [m.value, m.label])) as Record<Method, string>
const SMOOTHING: { value: SmoothingChoice; label: string }[] = [
  { value: 'reml', label: 'REML' },
  { value: 'gcv', label: 'GCV' },
  { value: 'fixed', label: 'fixed λ' },
]
const STEP_LADDER = [20, 50, 100, 200, 500, 1000, 2000]

const createWorker = () => new Worker(new URL('./showcase.worker.ts', import.meta.url), { type: 'module' })

/** Keep the last finished value while a new one runs. */
function useLastResult<R>(result: R | undefined, initial: R): R {
  const [held, setHeld] = useState(initial)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

/** A run as it landed, with the data and spec it was computed for. */
type Landed = { result: ExpectileRunResult; data: CurveData; spec: ModelSpec; showExp: boolean; dataKey: string }

const DEFAULTS = {
  case: 'sine' as CurveCase,
  noiseShape: 'normal' as NoiseShape,
  hetero: 2,
  cv: 0.5,
  fit: 'gaussian:identity',
  n: 300,
  seed: 1,
  k: 20,
  degree: 3,
  order: 2,
  raw: false as boolean,
  smoothing: 'reml' as SmoothingChoice,
  logLambda: 0,
  method: 'adam' as Method,
  steps: 500,
  gdScale: 1,
  sgdScale: 0.5,
  batch: 32,
  logRate: -1.3,
  memory: 10,
  respExpectiles: false as boolean,
  level: 0.9,
  edge: 'hi' as 'lo' | 'hi',
}

const EXPECTILE_CAPTION = (criterionName: string) =>
  `Top left: the data, the band between the τ_lo- and τ_hi-expectile curves at the played iteration (filled), and the true expectiles of the law of y dashed in ink. Each edge is its own model: it minimises J_τ, the asymmetric squared loss plus the penalty, at the λ that LAWS (iteratively reweighted least asymmetric squares, λ re-selected by ${criterionName} at each pass) settled on. P-IRLS is LAWS itself; gradient descent, SGD, Adam and L-BFGS minimise J_τ directly, by autodiff, from a flat start, so every method ends at the same band. Changing the level retrains both. An expectile band is not a quantile interval: its edges balance squared shortfalls, not counts, so the share inside need not equal the level (for binary outcomes no point lies strictly inside).`
const FAMILY_CAPTION =
  'Top left: the data, the fitted mean g⁻¹(η̂) at the played iteration with g⁻¹(η̂ ± 2 se), and the true mean dashed in ink; bottom right: the same fit on the link scale. Expectiles are defined on the response scale and are fitted with a Gaussian smoother that ignores the family and link: switch on “expectile band of y” to fit them here.'

export function ExpectileShowcase() {
  const t = useTokens()
  const { values: v, set } = useParams(DEFAULTS)

  // ── Data: drawn on the page; its truth knows the whole law, so the true expectiles. ──────────────────────────────
  const which = v.case
  const glm = GLM.has(which)
  const dataKey = [
    which,
    v.n,
    v.seed,
    glm ? '' : v.noiseShape,
    glm ? '' : v.hetero,
    which === 'gamma' ? v.cv : '',
  ].join('|')
  const data = useMemo(
    () => curveData(v.seed, { case: which, n: v.n, noiseShape: v.noiseShape, hetero: v.hetero, cv: v.cv }),
    // eslint-disable-next-line react-hooks/exhaustive-deps -- keyed by value
    [dataKey],
  )

  // ── The smooth, λ and the fitted family. ─────────────────────────────────────────────────────────────────────────
  const fixed = v.smoothing === 'fixed'
  const lambda = 10 ** v.logLambda
  const [famName, linkName] = (glm ? v.fit : 'gaussian:identity').split(':') as [FamilyName, LinkName]
  const showExp = !glm || v.respExpectiles
  // The band's levels: τ_lo = (1 − level)/2 and τ_hi = 1 − τ_lo, rounded to drop float noise.
  const tauLo = Math.round(((1 - v.level) / 2) * 1e6) / 1e6
  const tauHi = Math.round((1 - tauLo) * 1e6) / 1e6
  const taus = useMemo(() => (showExp ? [tauLo, tauHi] : NO_TAUS), [showExp, tauLo, tauHi])
  const spec = useMemo(
    (): ModelSpec => ({
      rows: data.x.map((x) => [x]),
      y: data.y,
      terms: [{ feature: 0, basis: 'ps', k: v.k, degree: v.degree, order: v.order }],
      family: showExp ? 'gaussian' : famName,
      link: showExp ? 'identity' : linkName,
      smoothing: v.smoothing,
      lambda,
    }),
    // eslint-disable-next-line react-hooks/exhaustive-deps -- λ matters only when fixed
    [data, v.k, v.degree, v.order, showExp, famName, linkName, v.smoothing, fixed ? lambda : 0],
  )
  const request = useMemo((): RunRequest => {
    const m = v.method
    return m === 'gradient-descent'
      ? { method: m, steps: v.steps, stepScale: v.gdScale }
      : m === 'sgd'
        ? { method: m, steps: v.steps, stepScale: v.sgdScale, batch: v.batch }
        : m === 'adam'
          ? { method: m, steps: v.steps, learningRate: 10 ** v.logRate }
          : m === 'lbfgs'
            ? { method: m, steps: v.steps, memory: v.memory }
            : { method: m, steps: v.steps }
  }, [v.method, v.steps, v.gdScale, v.sgdScale, v.batch, v.logRate, v.memory])

  // ── Training, in a worker: the two expectile models of the band, or the family GAM, with their paths over λ. ────
  const stages = useMemo(
    () => [
      workerStage<unknown, ExpectileRunResult>({
        name: 'fitting',
        createWorker,
        input: (): ExpectileRunInput => ({
          kind: 'expectile',
          spec,
          taus,
          request,
          grid: GRID_ROWS,
          logLambdas: PATH_LN,
        }),
      }),
      { name: 'landing', run: (result: ExpectileRunResult): Landed => ({ result, data, spec, showExp, dataKey }) },
    ],
    [spec, taus, request, data, showExp, dataKey],
  )
  const job = useJob<Landed>({ stages, inputs: [stages] })
  const landed = useLastResult<Landed | null>(job.phase === 'done' ? job.result : undefined, null)
  const models = landed?.result.models ?? []
  const shownExp = landed?.showExp ?? showExp
  // The model the hyperparameter panels describe: the chosen edge of the band, or the family GAM.
  const subject: TrainedModel | null = models[shownExp ? (v.edge === 'lo' ? 0 : 1) : 0] ?? null

  // ── The played iteration (both models step together; a finished one stays at its last state). ──────────────────
  const count = Math.max(1, ...models.map((m) => m.run.betas.length))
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
  const step = Math.min(playback.frame, count - 1)
  const at = useCallback((m: TrainedModel) => Math.min(step, m.run.betas.length - 1), [step])

  // ── The truth: the mean on the fitted link's scale, and the true expectile band. ─────────────────────────────────
  const shown = landed?.data ?? data
  const shownLink = landed?.spec.link ?? linkName
  const truthMean = useMemo(() => {
    const mean = shown.truth.mean(GRID_X)
    return { mean, eta: Array.from(toFlat(families.linkByName(shownLink).link(mean))) }
  }, [shown, shownLink])
  const bandLo = shownExp ? models[0]?.tau : undefined
  const bandHi = shownExp ? models[1]?.tau : undefined
  const truthBand = useMemo(
    () =>
      bandLo !== undefined && bandLo !== null && bandHi !== undefined && bandHi !== null
        ? {
            lo: shown.truth.expectile(GRID_X, bandLo),
            hi: shown.truth.expectile(GRID_X, bandHi),
            inside: shown.truth.shareBelow(bandHi) - shown.truth.shareBelow(bandLo),
          }
        : null,
    [shown, bandLo, bandHi],
  )

  // ── Each model at the played iteration. ──────────────────────────────────────────────────────────────────────────
  const layout = landed?.result.layout
  const curves = useMemo(
    () => (layout ? models.map((m) => rowsTimes(layout.grids[0] ?? new Float64Array(), m.run.betas[at(m)] ?? [])) : []),
    [layout, models, at],
  )
  const bandNow = useMemo(() => {
    const [m0, m1] = models
    const [lo, hi] = curves
    if (!shownExp || !m0 || !m1 || !lo || !hi) return null
    const inside = (m1.below[at(m1)] ?? Number.NaN) - (m0.below[at(m0)] ?? Number.NaN)
    return { lo, hi, inside, crossed: lo.some((x, i) => x > (hi[i] ?? x)) }
  }, [shownExp, models, curves, at])

  // The subject's fit context at this iteration: the family GAM's own problem, or the expectile's Gaussian problem
  // weighted by |τ − 1[y < η]| at the played β; and its penalty βᵀS_λβ.
  const subjectStep = subject ? at(subject) : 0
  const subjectBeta = subject?.run.betas[subjectStep]
  const subjectFit = useMemo(() => {
    if (!landed || !layout || !subject || !subjectBeta) return null
    const { spec: sp } = landed
    const base = problemFromLayout(layout, sp.y, sp.family, sp.link)
    const logLambda = subject.lambdas.map(Math.log)
    const tau = subject.tau
    let problem = base
    if (tau !== null) {
      const eta = rowsTimes(layout.X, subjectBeta)
      problem = { ...base, prior: Float64Array.from(sp.y, (y, i) => (y < (eta[i] ?? 0) ? 1 - tau : tau)) }
    }
    try {
      const ctx = contextAt(problem, subjectBeta, logLambda, subject.scale)
      const S = assemblePenalty(layout.structure, logLambda)
      const p = layout.p
      let pen = 0
      for (let a = 0; a < p; a++)
        for (let b = 0; b < p; b++) pen += (subjectBeta[a] ?? 0) * (S[a * p + b] ?? 0) * (subjectBeta[b] ?? 0)
      return { ctx, pen }
    } catch {
      return null
    }
  }, [landed, layout, subject, subjectBeta])

  // The family GAM: the mean on the response scale with its band, and the link scale.
  const familyCurves = useMemo(() => {
    if (shownExp || !subjectFit || !layout) return null
    const all = Array.from({ length: layout.p }, (_, c) => c)
    const b = effectBand(subjectFit.ctx, layout.grids[0] ?? new Float64Array(), all)
    const inv = (a: number[]) => Array.from(toFlat(subjectFit.ctx.problem.link.inverse(a)))
    const lowerMu = inv(b.lower)
    const upperMu = inv(b.upper)
    return {
      eta: b.fit,
      lowerEta: b.lower,
      upperEta: b.upper,
      mu: inv(b.fit),
      // A decreasing link (inverse) swaps the ends of the band.
      lowerMu: lowerMu.map((x, i) => Math.min(x, upperMu[i] ?? x)),
      upperMu: upperMu.map((x, i) => Math.max(x, lowerMu[i] ?? x)),
    }
  }, [shownExp, subjectFit, layout])

  // The subject's basis: its centred columns, or each times its coefficient with their sum (the smooth).
  const basis = useMemo(() => {
    const term = layout?.terms[0]
    const grid = layout?.grids[0]
    if (!layout || !term || !grid || !subjectBeta) return null
    const cols = columnsOf(term)
    const ones = new Array<number>(layout.p).fill(1)
    const columns = weightedColumns(grid, layout.p, cols, v.raw ? ones : subjectBeta)
    const sum = v.raw ? null : GRID_X.map((_, i) => columns.reduce((a, c) => a + (c[i] ?? 0), 0))
    return { lines: columns, sum, size: cols.length }
  }, [layout, subjectBeta, v.raw])

  // The criterion and EDF paths of the subject, held while λ is fixed (so a drag does not move them).
  const pathKey = [landed?.dataKey, v.k, v.degree, v.order, subject?.tau, shownExp ? '' : v.fit].join('|')
  const [heldPath, setHeldPath] = useState<{ key: string; path: TrainedModel['path'] } | null>(null)
  if (subject && (!fixed || heldPath?.key !== pathKey) && heldPath?.path !== subject.path)
    setHeldPath({ key: pathKey, path: subject.path })
  const path = heldPath?.key === pathKey ? heldPath.path : (subject?.path ?? null)

  const traces = useMemo(
    () =>
      models.map((m) => ({
        tau: m.tau,
        x: m.run.objective.map((_, i) => i),
        y: m.run.objective.map((o) => Math.max(o - m.best, 1e-16)),
      })),
    [models],
  )

  const setLogLambda = useCallback(
    (x: number) => set({ smoothing: 'fixed', logLambda: Math.max(-6, Math.min(6, Math.round(x * 20) / 20)) }),
    [set],
  )

  // ── Colours: the two edges on an ordered scale by τ, clear of its palest end. ────────────────────────────────────
  const ramp = useMemo(() => sequentialRamp('blues', t.mode), [t.mode])
  const colourOf = useCallback((tau: number) => interpolateColours(ramp, 0.45 + 0.55 * tau), [ramp])

  // ── Numbers. ─────────────────────────────────────────────────────────────────────────────────────────────────────
  const J = subject?.run.objective[subjectStep] ?? Number.NaN
  const nObs = shown.y.length
  const pen = subjectFit?.pen ?? Number.NaN
  const dev = 2 * nObs * J - pen
  const subjectLambda = subject?.lambdas[0] ?? Number.NaN
  const handleAt = fixed ? v.logLambda : Math.log10(subjectLambda)
  const criterion = criterionOf(v.smoothing, shownExp ? 'gaussian' : (landed?.spec.family ?? famName))
  const criterionName = CRITERION_NAME[criterion]
  const running = job.phase === 'running'
  const error = job.phase === 'error' ? (job.error instanceof Error ? job.error.message : String(job.error)) : null
  const nullDeviance = useMemo(() => {
    const problem = subjectFit?.ctx.problem
    if (shownExp || !problem) return Number.NaN
    let mean = 0
    for (const y of problem.y) mean += y / problem.y.length
    return Array.from(
      toFlat(problem.family.deviance(problem.y, new Array<number>(problem.y.length).fill(mean))),
    ).reduce((a, b) => a + b, 0)
  }, [shownExp, subjectFit])

  // ── Charts. ──────────────────────────────────────────────────────────────────────────────────────────────────────
  const fade = running ? 0.5 : 1
  const yRange = useHeldRange(
    padRange(
      extentOf(
        [...shown.y, ...(truthBand ? [...truthBand.lo, ...truthBand.hi] : truthMean.mean)].filter(Number.isFinite),
      ) ?? [0, 1],
      0.05,
    ),
    `${landed?.dataKey ?? dataKey}|${shownExp}`,
  )
  const buildMain = useCallback(
    (fig: Figure) => {
      const layers = [
        points([{ name: 'data', x: shown.x, y: shown.y, colour: t.muted, size: 3, opacity: 0.5 }]),
        ...(bandNow && bandLo !== undefined && bandHi !== undefined
          ? [
              band([
                {
                  name: `band τ ∈ [${bandLo}, ${bandHi}]`,
                  x: GRID_X,
                  lower: bandNow.lo,
                  upper: bandNow.hi,
                  colour: colourOf(0.5),
                  opacity: 0.18,
                },
              ]),
            ]
          : []),
        ...(!shownExp && familyCurves
          ? [
              band([
                {
                  name: '± 2 se',
                  x: GRID_X,
                  lower: familyCurves.lowerMu,
                  upper: familyCurves.upperMu,
                  colour: t.tab0,
                  opacity: 0.2,
                },
              ]),
            ]
          : []),
        lines([
          ...(shownExp && truthBand
            ? [
                { name: 'true expectiles', x: GRID_X, y: truthBand.lo, colour: t.fg, dash: 'dashed' as const },
                { name: 'true expectiles', x: GRID_X, y: truthBand.hi, colour: t.fg, dash: 'dashed' as const },
              ]
            : []),
          ...(bandNow && typeof bandLo === 'number' && typeof bandHi === 'number'
            ? [
                {
                  name: `τ_lo = ${bandLo}`,
                  x: GRID_X,
                  y: bandNow.lo,
                  colour: colourOf(bandLo),
                  width: 2.5,
                  opacity: fade,
                },
                {
                  name: `τ_hi = ${bandHi}`,
                  x: GRID_X,
                  y: bandNow.hi,
                  colour: colourOf(bandHi),
                  width: 2.5,
                  opacity: fade,
                },
              ]
            : []),
          ...(!shownExp
            ? [{ name: 'true mean', x: GRID_X, y: truthMean.mean, colour: t.fg, dash: 'dashed' as const }]
            : []),
          ...(!shownExp && familyCurves
            ? [{ name: 'fitted mean', x: GRID_X, y: familyCurves.mu, colour: t.tab0, opacity: fade }]
            : []),
        ]),
      ]
      return cartesian(layers, {
        figure: fig,
        title: shownExp ? 'expectile band' : 'response scale',
        x: { label: 'x', limits: [0, 1] },
        y: { label: 'y', limits: yRange },
      })
    },
    [shown, shownExp, bandNow, bandLo, bandHi, familyCurves, truthBand, truthMean, yRange, fade, colourOf, t],
  )

  const critRange = useHeldRange(
    padRange(extentOf((path?.criterion ?? []).filter(Number.isFinite)) ?? [0, 1], 0.08),
    `${pathKey}|${criterionName}`,
  )
  const edfTop = Math.max(2, ...(path?.edf ?? []).filter(Number.isFinite)) * 1.05
  const edfRange = useHeldRange([0, edfTop], landed?.dataKey ?? dataKey)
  const buildCriterion = useCallback(
    (fig: Figure) =>
      cartesian(path ? [lines([{ name: criterionName, x: PATH_LOG10, y: path.criterion, colour: t.tab6 }])] : [], {
        figure: fig,
        legend: false,
        title: `${criterionName} against λ`,
        x: { label: 'log₁₀ λ', limits: [-6, 6] },
        y: { label: criterionName, limits: critRange },
      }),
    [path, criterionName, critRange, t],
  )
  const buildEdf = useCallback(
    (fig: Figure) =>
      cartesian(path ? [lines([{ name: 'EDF', x: PATH_LOG10, y: path.edf, colour: t.tab6 }])] : [], {
        figure: fig,
        legend: false,
        title: 'effective degrees of freedom',
        x: { label: 'log₁₀ λ', limits: [-6, 6] },
        y: { label: 'EDF', limits: edfRange },
      }),
    [path, edfRange, t],
  )
  const lambdaHandle = Number.isFinite(handleAt) ? (
    <DraggableLine
      axis="x"
      value={Math.max(-6, Math.min(6, handleAt))}
      onChange={setLogLambda}
      min={-6}
      max={6}
      step={0.05}
      label="λ"
    />
  ) : undefined

  const basisRange = useHeldRange(
    padRange(extentOf([...(basis?.lines.flat() ?? []), ...(basis?.sum ?? [])]) ?? [-1, 1], 0.06),
    `${landed?.dataKey ?? dataKey}|${v.raw}|${v.k}`,
  )
  const buildBasis = useCallback(
    (fig: Figure) =>
      cartesian(
        basis
          ? [
              lines([
                ...basis.lines.map((c, i) => ({
                  name: `B${i + 1}`,
                  x: GRID_X,
                  y: c,
                  colour: t.tab0,
                  width: 1,
                  opacity: 0.7,
                })),
                ...(basis.sum ? [{ name: 'sum: f(x)', x: GRID_X, y: basis.sum, colour: t.fg, width: 2.5 }] : []),
              ]),
            ]
          : [],
        {
          figure: fig,
          legend: false,
          title: basis
            ? `${v.raw ? 'centred B-spline basis' : 'basis × coefficients'}: ${basis.size} functions`
            : 'basis',
          x: { label: 'x', limits: [0, 1] },
          y: { label: v.raw ? 'Bⱼ(x)' : 'βⱼBⱼ(x)', limits: basisRange },
        },
      ),
    [basis, basisRange, v.raw, t],
  )

  const traceTop = Math.max(10, ...traces.flatMap((tr) => tr.y).filter(Number.isFinite))
  const traceRange: Range = [1e-16, 10 ** Math.ceil(Math.log10(traceTop))]
  const buildTrace = useCallback(
    (fig: Figure) =>
      cartesian(
        traces.length
          ? [
              lines(
                traces.map((tr) => ({
                  name: tr.tau === null ? 'fit' : `τ = ${tr.tau}`,
                  x: tr.x,
                  y: tr.y,
                  colour: tr.tau === null ? slot(t, 0) : colourOf(tr.tau),
                  markers: tr.x.length <= 60,
                  opacity: fade,
                })),
              ),
              points([
                {
                  name: 'this iteration',
                  x: traces.map((tr) => Math.min(step, tr.x.length - 1)),
                  y: traces.map((tr) => tr.y[Math.min(step, tr.y.length - 1)] ?? Number.NaN),
                  colour: t.fg,
                  symbol: 'diamond',
                  size: 10,
                },
              ]),
            ]
          : [],
        {
          figure: fig,
          title: 'training trace',
          x: { label: 'iteration', limits: [0, Math.max(1, count - 1)] },
          y: { label: 'J − J*', scale: 'log', limits: traceRange },
        },
      ),
    // eslint-disable-next-line react-hooks/exhaustive-deps -- traceRange follows traces
    [traces, step, count, fade, colourOf, t, traceRange[1]],
  )

  const etaRange = useHeldRange(
    padRange(
      extentOf(
        [...truthMean.eta, ...(familyCurves ? [...familyCurves.lowerEta, ...familyCurves.upperEta] : [])].filter(
          Number.isFinite,
        ),
      ) ?? [-1, 1],
      0.06,
    ),
    `${landed?.dataKey ?? dataKey}|${v.fit}`,
  )
  const buildLink = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          ...(familyCurves
            ? [
                band([
                  {
                    name: '± 2 se',
                    x: GRID_X,
                    lower: familyCurves.lowerEta,
                    upper: familyCurves.upperEta,
                    colour: t.tab0,
                    opacity: 0.2,
                  },
                ]),
              ]
            : []),
          lines([
            { name: 'true η', x: GRID_X, y: truthMean.eta, colour: t.fg, dash: 'dashed' as const },
            ...(familyCurves ? [{ name: 'fitted η', x: GRID_X, y: familyCurves.eta, colour: t.tab0 }] : []),
          ]),
        ],
        {
          figure: fig,
          title: 'link scale',
          x: { label: 'x', limits: [0, 1] },
          y: { label: 'η (link scale)', limits: etaRange },
        },
      ),
    [familyCurves, truthMean, etaRange, t],
  )

  // ── Equation, readouts, caption. ─────────────────────────────────────────────────────────────────────────────────
  const subjectTau = subject?.tau ?? null
  const equation = shownExp
    ? tex`\begin{aligned} \rho_\tau(u) &= \lvert\tau - \mathbb{1}[u < 0]\rvert\,u^2, \qquad \tau_{\mathrm{lo}} = \tfrac{1 - ${live(v.level, { digits: 2 })}}{2} = ${live(tauLo, { digits: 3 })},\ \ \tau_{\mathrm{hi}} = ${live(tauHi, { digits: 3 })} \\ J_{${subjectTau === null ? '\\tau' : String(subjectTau)}}(\beta) &= \tfrac{1}{2n}\Big[\textstyle\sum_i \rho_\tau(y_i - \mathbf{b}_i^\top\beta) + \lambda\,\beta^\top S\beta\Big] = \tfrac{1}{${2 * nObs}}\big[${live(dev, { digits: 4 })} + ${live(pen, { digits: 3 })}\big] = ${live(J, { digits: 5, strong: true })} \end{aligned}`
    : tex`\begin{aligned} g(\mu) &= \alpha + f(x), \qquad f = \textstyle\sum_j \beta_j B_j(x) \\ J(\beta) &= \tfrac{1}{2n}\big[D(\beta) + \lambda\,\beta^\top S\beta\big] = \tfrac{1}{${2 * nObs}}\big[${live(dev, { digits: 4 })} + ${live(pen, { digits: 3 })}\big] = ${live(J, { digits: 5, strong: true })} \end{aligned}`

  const readouts = [
    ...(shownExp && typeof bandLo === 'number' && typeof bandHi === 'number'
      ? [
          { label: 'τ_lo', value: String(bandLo) },
          { label: 'τ_hi', value: String(bandHi) },
          { label: 'points inside', value: bandNow ? pct(bandNow.inside) : '—' },
          { label: 'nominal level', value: pct(v.level) },
          { label: 'population inside the true band', value: pct(truthBand?.inside ?? Number.NaN) },
          ...(bandNow?.crossed ? [{ label: 'edges', value: 'cross' }] : []),
        ]
      : []),
    {
      label: subjectTau === null ? 'fit' : `edge τ = ${subjectTau}`,
      value: `${METHOD_LABEL[v.method]}, iteration ${subjectStep}`,
    },
    { label: 'J', value: f3(J) },
    { label: 'J − J*', value: subject ? f3(J - subject.best) : '—' },
    { label: '‖∇J‖', value: f3(subject?.run.gradNorm[subjectStep] ?? Number.NaN) },
    { label: 'EDF', value: f3(subjectFit?.ctx.edfTotal ?? Number.NaN) },
    { label: 'λ', value: f3(subjectLambda) },
    ...(!fixed && subject ? [{ label: criterionName, value: f3(subject.criterion) }] : []),
    ...(!shownExp && subjectFit
      ? [{ label: 'deviance explained', value: pct(1 - subjectFit.ctx.deviance / nullDeviance) }]
      : []),
    ...(running ? [{ label: 'computing', value: 'in a worker…' }] : []),
    ...(error ? [{ label: 'error', value: error }] : []),
  ]

  const caption = `${shown.description} ${shownExp ? EXPECTILE_CAPTION(criterionName) : FAMILY_CAPTION} Top right: the ${criterionName} criterion and the EDF against log₁₀ λ (for ${shownExp ? 'the chosen edge, at its asymmetric weights at the optimum' : 'this family and link'}); drag the λ line on either to fix λ there. Bottom: the basis of ${shownExp ? 'the chosen edge' : 'the fit'} at the played iteration (each centred B-spline times its coefficient, their sum the smooth), and J − J* of ${shownExp ? 'both models' : 'the fit'} by iteration. A larger k and degree make the basis more flexible; a larger λ shrinks the fit towards the penalty's null space, the polynomials of degree below the penalty order ${v.order}, so the EDF falls to ${v.order}; degree ${v.degree} sets how smooth each basis function is.`

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Smoothing hyperparameters and expectile bands"
      purpose="λ, the basis size, the spline degree and the penalty order set how flexible a P-spline is; two expectile GAMs at τ_lo and τ_hi make a band that widens and narrows with the noise, and the share of points inside it is not the level."
      playback={playback}
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · data" columns={4}>
            <Select
              label="case"
              value={which}
              options={CASES}
              onChange={(c) => set({ case: c, noiseShape: c === 'skewed' ? 'skewed' : 'normal', fit: naturalFit(c) })}
            />
            {!glm && (
              <Select label="noise" value={v.noiseShape} options={NOISE} onChange={(x) => set({ noiseShape: x })} />
            )}
            {!glm && (
              <NumberField
                label="heteroscedasticity h"
                value={v.hetero}
                onChange={(x) => set({ hetero: x })}
                min={0}
                max={4}
                step={0.1}
              />
            )}
            {glm && (
              <Select
                label="fitted family, link"
                value={v.fit}
                options={fitsOf(which)}
                onChange={(x) => set({ fit: x })}
              />
            )}
            {which === 'gamma' && (
              <NumberField
                label="coefficient of variation"
                value={v.cv}
                onChange={(x) => set({ cv: x })}
                min={0.2}
                max={1}
                step={0.05}
              />
            )}
            {glm && (
              <Toggle
                label="expectile band of y"
                value={v.respExpectiles}
                onChange={(x) => set({ respExpectiles: x })}
              />
            )}
            <NumberField label="n" value={v.n} onChange={(x) => set({ n: x })} min={50} max={1000} step={10} integer />
            <NumberField label="seed" value={v.seed} onChange={(x) => set({ seed: x })} min={1} max={20} integer />
          </ControlPanel>
          <ControlPanel title="2 · P-spline" columns={4}>
            <NumberField label="basis size k" value={v.k} onChange={(x) => set({ k: x })} min={4} max={40} integer />
            <Select
              label="B-spline degree"
              value={v.degree}
              options={[1, 2, 3, 4]}
              onChange={(x) => set({ degree: x })}
            />
            <Select label="penalty order" value={v.order} options={[1, 2, 3]} onChange={(x) => set({ order: x })} />
            <Toggle label="raw basis" value={v.raw} onChange={(x) => set({ raw: x })} />
          </ControlPanel>
          <ControlPanel title="3 · smoothing" columns={2}>
            <Choice
              label="λ chosen by"
              value={v.smoothing}
              options={SMOOTHING}
              onChange={(x) => set({ smoothing: x })}
            />
            {fixed && (
              <NumberField
                label="log₁₀ λ"
                value={v.logLambda}
                onChange={(x) => set({ logLambda: x })}
                min={-6}
                max={6}
                step={0.05}
              />
            )}
          </ControlPanel>
          <ControlPanel title="4 · training" columns={4}>
            <Select label="method" value={v.method} options={METHODS} onChange={(x) => set({ method: x })} />
            <NumberField
              label="max iterations"
              value={v.steps}
              onChange={(x) => set({ steps: x })}
              min={1}
              max={5000}
              integer
              ladder={STEP_LADDER}
            />
            {v.method === 'gradient-descent' && (
              <NumberField
                label="step size × L"
                value={v.gdScale}
                onChange={(x) => set({ gdScale: x })}
                min={0.1}
                max={2.4}
                step={0.05}
              />
            )}
            {v.method === 'sgd' && (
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
            {v.method === 'sgd' && (
              <NumberField
                label="step size × L"
                value={v.sgdScale}
                onChange={(x) => set({ sgdScale: x })}
                min={0.05}
                max={2.4}
                step={0.05}
              />
            )}
            {v.method === 'adam' && (
              <NumberField
                label="log₁₀ learning rate"
                value={v.logRate}
                onChange={(x) => set({ logRate: x })}
                min={-3}
                max={0}
                step={0.05}
              />
            )}
            {v.method === 'lbfgs' && (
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
          </ControlPanel>
          {showExp && (
            <ControlPanel title="5 · expectile band" columns={2}>
              <NumberField
                label="level"
                value={v.level}
                onChange={(x) => set({ level: x })}
                min={0.5}
                max={0.99}
                step={0.01}
              />
              <Choice
                label="basis, λ and criterion of"
                value={v.edge}
                options={[
                  { value: 'hi', label: 'upper edge τ_hi' },
                  { value: 'lo', label: 'lower edge τ_lo' },
                ]}
                onChange={(x) => set({ edge: x })}
              />
            </ControlPanel>
          )}
          <ControlPanel title="iterations" columns={1}>
            <Player controller={playback} stamp={(f) => `iteration ${f}`} />
          </ControlPanel>
        </div>
      }
      readouts={readouts}
      caption={caption}
    >
      <div className="flex flex-col gap-2">
        <Equation>{equation}</Equation>
        <div className="grid gap-2 md:grid-cols-[minmax(0,2fr)_minmax(0,1fr)]">
          <ResponsiveChart aspect={1.5} narrowAspect={1.2} build={buildMain} />
          <div className="flex min-w-0 flex-col gap-1">
            <ResponsiveChart aspect={1.5} build={buildCriterion} overlay={lambdaHandle} />
            <ResponsiveChart aspect={1.5} build={buildEdf} overlay={lambdaHandle} />
          </div>
        </div>
        <div className={glm && !shownExp ? 'grid gap-2 md:grid-cols-3' : 'grid gap-2 md:grid-cols-2'}>
          <ResponsiveChart aspect={1.4} build={buildBasis} />
          <ResponsiveChart aspect={1.4} build={buildTrace} />
          {glm && !shownExp && <ResponsiveChart aspect={1.4} build={buildLink} />}
        </div>
      </div>
    </FigureFrame>
  )
}
