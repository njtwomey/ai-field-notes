/**
 * GAM specimens on omai-engine: partial effects of a Gaussian GAM with Bayesian bands, partial residuals and posterior
 * draws (`gamProblem`, `fitGam`, `fitContext`, `termBand`, `simulateCurves`); backfitting sweep by sweep
 * (`backfittingAlgorithm`); and an explainable boosting machine's shapes as rounds accumulate (`cyclicBoosting`).
 */
import { useCallback, useMemo } from 'react'
import { cyclicBoosting, type GlassBoxModel } from 'omai-engine/ensembles'
import {
  assemblePenalty,
  backfittingAlgorithm,
  evaluateDesign,
  fitContext,
  fitGam,
  GAM_DEFAULTS,
  type GamHyper,
  type GamProblem,
  gamProblem,
  s,
  simulateCurves,
  type SmoothingMethod,
  termBand,
} from 'omai-engine/gam'
import { Generator, keyFromPath } from 'omai-engine/random'
import { toFlat } from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'
import { band, cartesian, lines, points } from 'omai-render/charts'
import { extentOf, type Figure, padRange, type Range } from 'omai-render/figure'
import {
  Choice,
  ControlPanel,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  Toggle,
  usePlayback,
  useParams,
  useTokens,
} from 'omai-render/react'
import { useHeldRange } from '@lab/kit/plot/data'
import { formatValue } from '@lab/views/format'

const N = 300
const GRID_X = Array.from({ length: 101 }, (_, i) => i / 100)
const TERMS = [0, 1, 2]

/** The true effects: a periodic one, a parabola and a line. */
const EFFECTS: ((x: number) => number)[] = [
  (x) => Math.sin(2 * Math.PI * x) + 0.5 * Math.cos(4 * Math.PI * x),
  (x) => 4 * (x - 0.5) ** 2,
  (x) => 1.5 * (x - 0.5),
]

/** Three features uniform on [0, 1] and y = f₁(x₁) + f₂(x₂) + f₃(x₃) + noise, from a keyed generator. */
function additive(seed: string, noise = 0.4) {
  const g = new Generator(keyFromPath(0, seed))
  const u = toFlat(g.uniform([N, 3]))
  const e = toFlat(g.normal([N]))
  const rows = Array.from({ length: N }, (_, i) => [u[3 * i] ?? 0, u[3 * i + 1] ?? 0, u[3 * i + 2] ?? 0])
  const y = rows.map((r, i) => TERMS.reduce((acc, j) => acc + (EFFECTS[j]?.(r[j] ?? 0) ?? 0), 0) + noise * (e[i] ?? 0))
  // Each true effect centred on the data, as the fitted smooths are.
  const centred = TERMS.map((j) => {
    const f = EFFECTS[j] ?? (() => 0)
    const mean = rows.reduce((acc, r) => acc + f(r[j] ?? 0), 0) / N
    return GRID_X.map((x) => f(x) - mean)
  })
  return { rows, y, centred }
}

/** Grid rows for term j: feature j along the grid, the others at ½ (they do not enter term j's columns). */
const gridRows = (j: number) => GRID_X.map((x) => [0, 1, 2].map((c) => (c === j ? x : 0.5)))

/** Term j's contribution X_j β_j at the given rows. */
function termValues(problem: GamProblem, beta: ArrayLike<number>, j: number, rows: number[][]): number[] {
  const t = problem.design.terms[j]
  if (!t) return []
  const { X, n } = evaluateDesign(problem.design, rows)
  const p = problem.design.p
  return Array.from({ length: n }, (_, i) => {
    let a = 0
    for (let c = t.offset; c < t.offset + t.width; c++) a += (X[i * p + c] ?? 0) * (beta[c] ?? 0)
    return a
  })
}

const hyperOf = (k: number | undefined, method: SmoothingMethod, sp?: number[]): GamHyper => ({
  ...GAM_DEFAULTS,
  terms: TERMS.map((j) => (k === undefined ? s(j) : s(j, { k }))),
  method,
  sp,
})

const METHOD_OPTIONS: { value: SmoothingMethod; label: string }[] = [
  { value: 'reml', label: 'REML' },
  { value: 'gcv', label: 'GCV' },
  { value: 'fixed', label: 'fixed (λ = 1)' },
]

const LABELS = ['s(x1)', 's(x2)', 's(x3)']

/** A Gaussian GAM: each partial effect with its Bayesian band, partial residuals and posterior draws. */
export function PartialEffects() {
  const tk = useTokens()
  const { values: v, set } = useParams({
    method: 'reml' as SmoothingMethod,
    k: 12,
    residuals: true as boolean,
    draws: false as boolean,
    count: 20,
  })
  const { method, k, residuals: showResiduals, draws: showDraws, count } = v
  const data = useMemo(() => additive('gam-partial'), [])
  const fit = useMemo(() => {
    const hyper = hyperOf(k, method, method === 'fixed' ? [1, 1, 1] : undefined)
    const problem = gamProblem(data.rows, data.y, hyper)
    const { state } = fitGam(problem, hyper)
    return { problem, state, ctx: fitContext(problem, state) }
  }, [data, k, method])
  const panels = useMemo(
    () =>
      TERMS.map((j) => {
        const b = termBand(fit.ctx, j, gridRows(j))
        const f = Array.from(b.fit)
        const se = Array.from(b.se)
        // Partial residuals: the working residual plus the term at the data (y − μ + f_j(x_j) for a Gaussian model).
        const atData = termValues(fit.problem, fit.state.beta, j, data.rows)
        return {
          f,
          upper: f.map((val, i) => val + 2 * (se[i] ?? 0)),
          lower: f.map((val, i) => val - 2 * (se[i] ?? 0)),
          xs: data.rows.map((r) => r[j] ?? 0),
          residuals: data.y.map((y, i) => y - (fit.state.eta[i] ?? 0) + (atData[i] ?? 0)),
        }
      }),
    [fit, data],
  )
  // Posterior draws of each term, joined into one NaN-broken curve per panel.
  const draws = useMemo(() => {
    if (!showDraws) return null
    return TERMS.map((j) => {
      const flat = simulateCurves(fit.ctx, gridRows(j), count, keyFromPath(0, 'gam-draws', j), { term: j })
      const m = GRID_X.length
      const x: number[] = []
      const y: number[] = []
      for (let d = 0; d < count; d++) {
        for (let i = 0; i < m; i++) {
          x.push(GRID_X[i] ?? 0)
          y.push(flat[d * m + i] ?? Number.NaN)
        }
        x.push(Number.NaN)
        y.push(Number.NaN)
      }
      return { x, y }
    })
  }, [fit, showDraws, count])
  const yRange = useHeldRange(
    padRange(
      extentOf(
        panels.flatMap((p, j) => [
          ...p.upper,
          ...p.lower,
          ...(data.centred[j] ?? []),
          ...(showResiduals ? p.residuals : []),
        ]),
      ) ?? [-1, 1],
      0.04,
    ),
  )
  const build = (j: number) => (fig: Figure) => {
    const p = panels[j]
    if (!p) return cartesian([], { figure: fig })
    return cartesian(
      [
        ...(showResiduals
          ? [points([{ name: 'partial residuals', x: p.xs, y: p.residuals, colour: tk.muted, size: 3, opacity: 0.45 }])]
          : []),
        band([{ name: '± 2 se', x: GRID_X, lower: p.lower, upper: p.upper, colour: tk.tab0, opacity: 0.18 }]),
        lines([
          ...(draws?.[j]
            ? [{ name: 'draws', x: draws[j].x, y: draws[j].y, colour: tk.tab1, width: 1, opacity: 0.45 }]
            : []),
          {
            name: 'true effect (centred)',
            x: GRID_X,
            y: data.centred[j] ?? [],
            colour: tk.fg,
            dash: 'dashed' as const,
          },
          { name: `f${j + 1}`, x: GRID_X, y: p.f, colour: tk.tab0 },
        ]),
      ],
      {
        figure: fig,
        legend: false,
        x: { label: `x${j + 1}`, limits: [0, 1] },
        y: { label: 'partial effect', limits: yRange },
      },
    )
  }
  const lambdas = fit.state.logLambda.map(Math.exp)
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Partial effects with posterior bands"
      purpose="An additive model splits the fit into one curve per feature, each with a Bayesian ± 2 se band; REML or GCV picks a separate smoothness for each."
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · model" columns={2}>
            <Choice
              label="smoothing parameters by"
              value={method}
              options={METHOD_OPTIONS}
              onChange={(m) => set({ method: m })}
            />
            <NumberField label="basis size k" value={k} onChange={(n) => set({ k: n })} min={5} max={25} integer />
          </ControlPanel>
          <ControlPanel title="2 · reveal" columns={3}>
            <Toggle label="partial residuals" value={showResiduals} onChange={(b) => set({ residuals: b })} />
            <Toggle label="posterior draws" value={showDraws} onChange={(b) => set({ draws: b })} />
            {showDraws && (
              <NumberField
                label="draws"
                value={count}
                onChange={(n) => set({ count: n })}
                min={1}
                max={100}
                integer
                ladder={[5, 20, 50]}
              />
            )}
          </ControlPanel>
        </div>
      }
      readouts={[
        ...LABELS.map((l, j) => ({
          label: `${l}: EDF, λ`,
          value: `${formatValue(fit.state.edfTerms[j] ?? Number.NaN)}, ${formatValue(lambdas[j] ?? Number.NaN)}`,
        })),
        { label: 'σ̂', value: formatValue(Math.sqrt(fit.state.scale)) },
      ]}
      caption="Three features uniform on [0, 1]: a periodic effect of x₁ (sin 2πx + ½ cos 4πx), a parabola 4(x − ½)² in x₂ and a line 1.5(x − ½) in x₃, plus Gaussian noise with sd 0.4. REML and GCV give each smooth its own λ: the line gets a huge λ and about one EDF, the periodic term several. With 'fixed' every λ is 1, which on omai's penalty scale smooths every term to about 1.5 EDF. Blue: the fit and its ± 2 se band (V_β = (XᵀX + S_λ)⁻¹σ̂², omai-engine's termBand); ink dashed: the true effect, centred on the data as the fit is; thin orange: posterior draws (simulateCurves). The draws show the band's meaning: plausible curves, not a pointwise envelope."
    >
      <div className="grid gap-2 md:grid-cols-3">
        {TERMS.map((j) => (
          <div key={j} className="min-w-0">
            <ResponsiveChart aspect={240 / 280} build={build(j)} group="gam-partial" />
          </div>
        ))}
      </div>
    </FigureFrame>
  )
}

/** Backfitting, sweep by sweep. */
export function BackfittingSweeps() {
  const tk = useTokens()
  const data = useMemo(() => additive('gam-backfit', 0.3), [])
  const run = useMemo(() => {
    // The smoothing parameters REML picks on these data, then held fixed for backfitting and for the optimum.
    const reml = hyperOf(undefined, 'reml')
    const sp = fitGam(gamProblem(data.rows, data.y, reml), reml).state.logLambda.map(Math.exp)
    const hyper = hyperOf(undefined, 'fixed', sp)
    const problem = gamProblem(data.rows, data.y, hyper)
    const states = Array.from(
      iterate(backfittingAlgorithm(problem, hyper), { seed: 0, maxSteps: 30 }),
      (st) => st.state,
    )
    const S = assemblePenalty(problem.structure, sp.map(Math.log))
    const p = problem.design.p
    // The penalised RSS ‖y − η‖² + βᵀS_λβ of a state.
    const penalised = (beta: ArrayLike<number>, eta: ArrayLike<number>) => {
      let rss = 0
      for (let i = 0; i < N; i++) rss += ((data.y[i] ?? 0) - (eta[i] ?? 0)) ** 2
      let q = 0
      for (let a = 0; a < p; a++) for (let b = 0; b < p; b++) q += (beta[a] ?? 0) * (S[a * p + b] ?? 0) * (beta[b] ?? 0)
      return rss + q
    }
    const best = fitGam(problem, hyper).state.penalisedDeviance
    const values = states.map((st) => penalised(st.beta, st.eta))
    return { problem, states, sp, values, gap: values.map((val) => Math.max(val - best, 1e-14)) }
  }, [data])
  const count = run.states.length
  const playback = usePlayback(count, { fps: 60 })
  const k = Math.min(playback.frame, count - 1)
  const state = run.states[k]
  // Each term after this sweep: the term's columns times the sweep's coefficients, on a grid.
  const curves = useMemo(
    () => TERMS.map((j) => (state ? termValues(run.problem, state.beta, j, gridRows(j)) : [])),
    [run, state],
  )
  const yRange = useMemo((): Range => padRange(extentOf([...data.centred.flat(), -1, 1]) ?? [-2, 1.5], 0.08), [data])
  const buildTerm = (j: number) => (fig: Figure) =>
    cartesian(
      [
        lines([
          { name: 'true effect (centred)', x: GRID_X, y: data.centred[j] ?? [], colour: tk.fg, dash: 'dashed' },
          { name: `f${j + 1} after sweep ${k}`, x: GRID_X, y: curves[j] ?? [], colour: tk.tab0 },
        ]),
      ],
      {
        figure: fig,
        legend: false,
        x: { label: `x${j + 1}`, limits: [0, 1] },
        y: { label: 'partial effect', limits: yRange },
      },
    )
  const gapRange = useMemo((): Range => {
    const [lo, hi] = extentOf(run.gap) ?? [1e-14, 1]
    return [10 ** Math.floor(Math.log10(lo)), 10 ** Math.ceil(Math.log10(hi))]
  }, [run])
  const buildGap = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'penalised RSS − optimum',
              x: run.gap.map((_, i) => i),
              y: run.gap,
              colour: tk.tab0,
              markers: true,
            },
          ]),
          points([{ name: 'current', x: [k], y: [run.gap[k] ?? Number.NaN], colour: tk.fg, size: 9 }]),
        ],
        {
          figure: fig,
          legend: false,
          x: { label: 'sweep', limits: [0, Math.max(1, count - 1)] },
          y: { label: 'gap to optimum', scale: 'log', limits: gapRange },
        },
      ),
    [run, k, count, gapRange, tk],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Backfitting sweep by sweep"
      purpose="Backfitting smooths each feature's partial residual in turn, holding the other curves fixed; the sweeps converge to the penalised least-squares fit."
      controls={
        <ControlPanel title="sweeps" columns={1}>
          <Player controller={playback} stamp={(i) => `sweep ${i}`} />
        </ControlPanel>
      }
      playback={playback}
      readouts={[
        { label: 'intercept', value: formatValue(state?.beta[0] ?? Number.NaN) },
        {
          label: 'largest change in this sweep',
          value: state && Number.isFinite(state.change) ? formatValue(state.change) : '—',
        },
        { label: 'penalised RSS', value: formatValue(run.values[k] ?? Number.NaN) },
        { label: 'converged', value: String(state?.converged ?? false) },
        { label: 'λ (REML, held)', value: run.sp.map((l) => formatValue(l)).join(', ') },
      ]}
      caption="Blue: each curve after the chosen sweep (omai-engine's backfittingAlgorithm); ink dashed: the true effect, centred on the data. Sweep 0 starts every curve at zero. The first sweep already recovers most of each shape because the features are independent; later sweeps only trade small amounts between terms, and the penalised RSS falls to the P-IRLS optimum (fitGam at the same λ) geometrically (bottom, log scale; gaps below 10⁻¹⁴ are drawn at 10⁻¹⁴). Each smooth's λ is held at the value REML picks on these data."
    >
      <div className="flex flex-col gap-2">
        <div className="grid gap-2 md:grid-cols-3">
          {TERMS.map((j) => (
            <div key={j} className="min-w-0">
              <ResponsiveChart aspect={240 / 220} build={buildTerm(j)} group="gam-backfit" />
            </div>
          ))}
        </div>
        <ResponsiveChart aspect={720 / 150} narrowAspect={2.4} build={buildGap} />
      </div>
    </FigureFrame>
  )
}

const EBM_MAX_ROUNDS = 2000

/** A step function through a 1-D glass-box term: its value in each bin, between the cut points, on [0, 1]. */
function stepsOf(model: GlassBoxModel, j: number): { x: number[]; y: number[] } {
  const term = model.terms.find((t) => t.features.length === 1 && t.features[0] === j)
  if (!term || term.features.length !== 1) return { x: [], y: [] }
  const edges = term.edges as readonly number[]
  const values = term.values as readonly number[]
  const cuts = [0, ...edges, 1]
  return {
    x: values.flatMap((_, b) => [cuts[b] ?? 0, cuts[b + 1] ?? 1]),
    y: values.flatMap((val) => [val, val]),
  }
}

/** An explainable boosting machine's step-function shapes as rounds accumulate. */
export function EbmShapes() {
  const tk = useTokens()
  const { values: v, set } = useParams({ logRounds: 1 })
  const data = useMemo(() => additive('gam-ebm', 0.4), [])
  // One pass of the booster to the largest round count, keeping the model and the training MSE after every round.
  const run = useMemo(() => {
    const booster = cyclicBoosting({ x: data.rows, y: data.y }, { rounds: EBM_MAX_ROUNDS, learningRate: 0.02 })
    const models: GlassBoxModel[] = []
    const mse: number[] = []
    for (const { state } of iterate(booster.algorithm, { seed: 0, maxSteps: EBM_MAX_ROUNDS })) {
      models.push(booster.model(state))
      let sq = 0
      for (let i = 0; i < N; i++) sq += ((data.y[i] ?? 0) - (state.f[i] ?? 0)) ** 2
      mse.push(sq / N)
    }
    return { models, mse }
  }, [data])
  const rounds = Math.min(EBM_MAX_ROUNDS, Math.round(10 ** v.logRounds))
  const model = run.models[Math.min(rounds, run.models.length - 1)]
  const shapes = useMemo(() => TERMS.map((j) => (model ? stepsOf(model, j) : { x: [], y: [] })), [model])
  const build = (j: number) => (fig: Figure) =>
    cartesian(
      [
        lines([
          { name: 'true effect (centred)', x: GRID_X, y: data.centred[j] ?? [], colour: tk.fg, dash: 'dashed' },
          { name: `shape ${j + 1}`, x: shapes[j]?.x ?? [], y: shapes[j]?.y ?? [], colour: tk.tab0 },
        ]),
      ],
      {
        figure: fig,
        legend: false,
        x: { label: `x${j + 1}`, limits: [0, 1] },
        y: { label: 'shape', limits: [-1.5, 1.5] },
      },
    )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Explainable boosting: shapes from many small trees"
      purpose="An EBM adds one-split trees on binned features, one feature at a time with a small learning rate; the sum per feature is a step-function shape that converges on the true effect."
      controls={
        <ControlPanel title="boosting" columns={1}>
          <NumberField
            label="log₁₀ rounds"
            value={v.logRounds}
            onChange={(n) => set({ logRounds: n })}
            min={0}
            max={Math.log10(EBM_MAX_ROUNDS)}
            step={0.1}
          />
        </ControlPanel>
      }
      readouts={[
        { label: 'rounds', value: rounds },
        { label: 'training MSE', value: formatValue(run.mse[Math.min(rounds, run.mse.length - 1)] ?? Number.NaN) },
        { label: 'intercept', value: formatValue(model?.intercept ?? Number.NaN) },
      ]}
      caption="Blue: the learned shape (omai-engine's cyclic booster, 32 quantile bins per feature, learning rate 0.02); ink dashed: the true effect, centred on the data. After ten rounds each shape is a coarse, shrunken step; after hundreds it traces the true effect. The cyclic order keeps one feature from absorbing effects of another."
    >
      <div className="grid gap-2 md:grid-cols-3">
        {TERMS.map((j) => (
          <div key={j} className="min-w-0">
            <ResponsiveChart aspect={240 / 280} build={build(j)} group="gam-ebm" />
          </div>
        ))}
      </div>
    </FigureFrame>
  )
}
