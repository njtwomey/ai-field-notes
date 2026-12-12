/**
 * Global effects (omai-engine/explain): partial dependence against accumulated local effects for gradient-boosted
 * trees fitted to two strongly correlated features, and, for omai's additive data with one interaction, Friedman's H²
 * and the functional ANOVA decomposition, which separates a GAM's main effects from its interaction surface. Fits and
 * effects run in `effects.worker.ts` (`effects-study.ts`).
 */
import { useCallback, useMemo, useState } from 'react'
import { bars, cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  Choice,
  ControlPanel,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  Select,
  Toggle,
  useParams,
  useTokens,
  useHeldRange,
} from 'omai-render/react'
import { slot } from '@lab/kit/plot/data'
import {
  centred,
  correlatedData,
  correlatedTruth,
  type AnovaInput,
  type AnovaModel,
  type AnovaResult,
  type AnovaSetup,
  type PdEffect,
  type PdInput,
  type PdSetup,
} from './effects-study'
import { FitRow } from './fit-row'
import { fmt } from './mlp'
import { useWorkerJob } from './use-worker-job'

const createWorker = () => new Worker(new URL('./effects.worker.ts', import.meta.url), { type: 'module' })

const range = (xs: readonly number[], pad = 0.05): [number, number] => {
  const v = xs.filter(Number.isFinite)
  if (v.length === 0) return [-1, 1]
  const lo = Math.min(...v)
  const hi = Math.max(...v)
  const d = Math.max(hi - lo, 1e-6) * pad
  return [lo - d, hi + d]
}

/** Root mean square distance of a curve from the true effect, centred over the curve's own points. */
const distance = (feature: number, xs: readonly number[], curve: readonly number[]) => {
  const truth = centred(xs.map((u) => correlatedTruth(feature, u)))
  return Math.sqrt(curve.reduce((a, v, k) => a + (v - (truth[k] ?? 0)) ** 2, 0) / Math.max(1, curve.length))
}

const NO_EFFECTS: PdEffect[] = []
const FEATURES = [
  { value: 0, label: 'x₁ (true effect x₁)' },
  { value: 1, label: 'x₂ (true effect x₂²)' },
]

export function EffectsShowcase() {
  const tk = useTokens()
  const { values: v, set } = useParams({
    correlation: 0.98,
    n: 500,
    noise: 0.1,
    seed: 0,
    stages: 200,
    depth: 3,
    feature: 1 as number,
    bins: 12,
    where: true as boolean,
  })
  const current: PdSetup = {
    correlation: v.correlation,
    n: Math.max(50, Math.round(v.n)),
    noise: v.noise,
    seed: Math.round(v.seed),
    stages: Math.max(1, Math.round(v.stages)),
    depth: Math.max(1, Math.round(v.depth)),
  }
  const bins = Math.max(2, Math.round(v.bins))
  const feature = v.feature === 0 ? 0 : 1
  const [fitted, setFitted] = useState<PdSetup | null>(null)
  const stale = fitted !== null && JSON.stringify(fitted) !== JSON.stringify(current)
  const shown = fitted ?? current
  const data = useMemo(
    () => correlatedData({ n: shown.n, correlation: shown.correlation, noise: shown.noise, seed: shown.seed }),
    [shown.n, shown.correlation, shown.noise, shown.seed],
  )
  const study = useWorkerJob<PdInput, PdEffect[]>(
    createWorker,
    'fitting and explaining',
    fitted ? { kind: 'pd', ...fitted, bins } : null,
    [fitted, bins],
    NO_EFFECTS,
  )
  const e = study.value[feature]
  const truth = useMemo(() => (e ? centred(e.grid.map((u) => correlatedTruth(feature, u))) : []), [e, feature])

  // Where partial dependence evaluates the model: every grid value paired with every row's other feature (a sample).
  const queries = useMemo(() => {
    if (!e) return { x: [], y: [] }
    const n = data.x.length
    const m = Math.min(n, 80)
    const rows = Array.from({ length: m }, (_, k) => data.x[Math.floor((k * n) / m)] ?? [0, 0])
    const other = 1 - feature
    const pts = e.grid
      .filter((_, k) => k % 4 === 0)
      .flatMap((g) => rows.map((r) => (feature === 0 ? [g, r[other] ?? 0] : [r[other] ?? 0, g])))
    return { x: pts.map((p) => p[0] ?? 0), y: pts.map((p) => p[1] ?? 0) }
  }, [e, data, feature])

  const box = useMemo(() => range(data.x.flat(), 0.03), [data])
  const buildData = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([
            ...(v.where && queries.x.length
              ? [{ name: 'PD queries', ...queries, colour: tk.muted, size: 3, opacity: 0.6 }]
              : []),
            {
              name: 'rows',
              x: data.x.map((r) => r[0] ?? 0),
              y: data.x.map((r) => r[1] ?? 0),
              colour: slot(tk, 0),
              size: 5,
              opacity: 0.8,
            },
          ]),
        ],
        { figure: fig, x: { label: 'x₁', limits: box }, y: { label: 'x₂', limits: box }, aspect: 'equal' },
      ),
    [data, queries, v.where, box, tk],
  )
  const effectRange = useHeldRange(
    range([...truth, ...(e?.pd ?? []), ...(e?.ale.y ?? [])]),
    `${feature}-${JSON.stringify(fitted)}`,
  )
  const buildEffect = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            ...(e ? [{ name: 'true effect', x: e.grid, y: truth, colour: tk.fg, width: 2.5 }] : []),
            ...(e
              ? [
                  {
                    name: 'partial dependence',
                    x: e.grid,
                    y: e.pd,
                    colour: slot(tk, 2),
                    opacity: study.stale ? 0.4 : 1,
                  },
                  {
                    name: 'ALE',
                    x: e.ale.x,
                    y: e.ale.y,
                    colour: slot(tk, 3),
                    markers: true,
                    opacity: study.stale ? 0.4 : 1,
                  },
                ]
              : []),
          ]),
        ],
        {
          figure: fig,
          x: { label: feature === 0 ? 'x₁' : 'x₂', limits: e ? range(e.grid, 0.02) : [-1, 1] },
          y: { label: 'centred effect on the prediction', limits: effectRange },
        },
      ),
    [e, truth, study.stale, feature, effectRange, tk],
  )
  return (
    <>
      <FigureFrame
        width="fill"
        height="auto"
        title="Partial dependence extrapolates; ALE stays on the data"
        purpose="Partial dependence averages the model over every row with the feature set to each value, so with correlated features it queries combinations the model never saw; accumulated local effects average only small moves within each bin of the data, so they recover the true effect where partial dependence is pulled off it."
        controls={
          <div className="flex w-full flex-col gap-3">
            <ControlPanel title="1 · data and model" columns={3}>
              <NumberField
                label="correlation ρ of x₁ and x₂"
                value={v.correlation}
                onChange={(x) => set({ correlation: x })}
                min={0}
                max={0.99}
                step={0.01}
              />
              <NumberField
                label="rows n"
                value={current.n}
                onChange={(x) => set({ n: x })}
                min={50}
                max={5000}
                step={50}
                integer
              />
              <NumberField
                label="noise sd"
                value={v.noise}
                onChange={(x) => set({ noise: x })}
                min={0}
                max={0.5}
                step={0.01}
              />
              <NumberField
                label="seed"
                value={current.seed}
                onChange={(x) => set({ seed: x })}
                min={0}
                max={20}
                step={1}
                integer
              />
              <NumberField
                label="boosting stages"
                value={current.stages}
                onChange={(x) => set({ stages: x })}
                min={1}
                max={2000}
                step={50}
                integer
              />
              <NumberField
                label="tree depth"
                value={current.depth}
                onChange={(x) => set({ depth: x })}
                min={1}
                max={8}
                step={1}
                integer
              />
            </ControlPanel>
            <ControlPanel title="2 · effect" columns={3}>
              <Choice label="feature" value={feature} options={FEATURES} onChange={(x) => set({ feature: x })} />
              <NumberField
                label="ALE bins"
                value={bins}
                onChange={(x) => set({ bins: x })}
                min={2}
                max={60}
                step={1}
                integer
              />
              <Toggle label="where each method queries the model" value={v.where} onChange={(x) => set({ where: x })} />
            </ControlPanel>
            <FitRow
              label="3 · fit"
              fitted={fitted !== null}
              stale={stale}
              running={study.running}
              progress={study.progress}
              error={study.error}
              onFit={() => setFitted({ ...current })}
              status={`gradient boosting: ${shown.stages} trees of depth ${shown.depth}${study.running ? ' · computing…' : ''}`}
            />
          </div>
        }
        readouts={[
          {
            label: 'RMS distance from the true effect: partial dependence',
            value: e ? fmt(distance(feature, e.grid, e.pd)) : '—',
          },
          { label: 'ALE', value: e ? fmt(distance(feature, e.ale.x, e.ale.y)) : '—' },
        ]}
        caption={`Data (seeded, composed from omai-engine's uniform and normal draws): ${data.x.length} rows with x₁ ~ U(−1, 1) and x₂ = ρx₁ + √(1 − ρ²) z, z ~ U(−1, 1), and y = x₁ + x₂² + noise, so the true effect of x₁ is x₁ and of x₂ is x₂². Press Train to fit omai's gradient-boosted trees by squared loss in a worker. Left: the rows (colour) and, when shown, the queries partial dependence makes (grey): every grid value paired with every row's other feature, far off the diagonal band the data occupy when ρ is near 1; ALE's queries stay at the rows, moved only to their bin's edges. Right: the true effect (ink), partial dependence (41 points over the feature's range) and ALE (${bins} quantile bins), each centred to mean zero over its points. Set ρ to 0 and the two agree; raise it and partial dependence bends where the trees extrapolate.`}
      >
        <div className="grid w-full grid-cols-1 gap-3 md:grid-cols-[42fr_58fr]">
          <ResponsiveChart className="min-w-0" square build={buildData} />
          <ResponsiveChart className="min-w-0" aspect={1.35} build={buildEffect} />
        </div>
      </FigureFrame>
      <InteractionFigure />
    </>
  )
}

// ── Interactions and functional ANOVA ────────────────────────────────────────────────────────────────────────────────

const MODELS: { value: AnovaModel; label: string }[] = [
  { value: 'gam-ti', label: 'GAM: s(x₁) + s(x₂) + s(x₃) + ti(x₁, x₂)' },
  { value: 'gam', label: 'GAM: s(x₁) + s(x₂) + s(x₃)' },
  { value: 'boosting', label: 'gradient boosting (300 trees, depth 3)' },
]
const MAIN = [
  { value: 0, label: 'x₁ (true 2 sin 2πx₁)' },
  { value: 1, label: 'x₂ (true e^{2x₂} − c)' },
  { value: 2, label: 'x₃ (true 4(x₃ − ½)² − ⅓)' },
]
const SHARE_NAMES = ['x₁', 'x₂', 'x₃', 'x₁x₂', 'x₁x₃', 'x₂x₃', 'higher']
const H_NAMES = ['x₁', 'x₂', 'x₃', 'x₁x₂', 'x₁x₃', 'x₂x₃']

function InteractionFigure() {
  const tk = useTokens()
  const { values: v, set } = useParams({
    strength: 3,
    n: 500,
    seed: 0,
    model: 'gam-ti' as AnovaModel,
    feature: 0 as number,
  })
  const current: AnovaSetup = {
    strength: v.strength,
    n: Math.max(50, Math.round(v.n)),
    seed: Math.round(v.seed),
    model: v.model,
  }
  const feature = Math.min(2, Math.max(0, Math.round(v.feature)))
  const [fitted, setFitted] = useState<AnovaSetup | null>(null)
  const stale = fitted !== null && JSON.stringify(fitted) !== JSON.stringify(current)
  const shown = fitted ?? current
  const study = useWorkerJob<AnovaInput, AnovaResult | null>(
    createWorker,
    'fitting and decomposing',
    fitted ? { kind: 'anova', ...fitted } : null,
    [fitted],
    null,
  )
  const r = study.value
  const effectRange = useHeldRange(
    range(r ? [...(r.main[feature] ?? []), ...(r.truth[feature] ?? []), ...(r.term?.[feature] ?? [])] : [-1, 1]),
    `${feature}-${JSON.stringify(fitted)}`,
  )
  const buildMain = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(
            r
              ? [
                  { name: 'true effect', x: r.grid, y: r.truth[feature] ?? [], colour: tk.fg, width: 2.5 },
                  {
                    name: 'main effect (functional ANOVA)',
                    x: r.grid,
                    y: r.main[feature] ?? [],
                    colour: slot(tk, 2),
                    markers: true,
                    opacity: study.stale ? 0.4 : 1,
                  },
                  ...(r.term
                    ? [
                        {
                          name: 'GAM term s(·)',
                          x: r.grid,
                          y: r.term[feature] ?? [],
                          colour: slot(tk, 3),
                          dash: 'dashed' as const,
                        },
                      ]
                    : []),
                ]
              : [],
          ),
        ],
        {
          figure: fig,
          x: { label: ['x₁', 'x₂', 'x₃'][feature], limits: [0, 1] },
          y: { label: 'centred main effect', limits: effectRange },
        },
      ),
    [r, feature, study.stale, effectRange, tk],
  )
  const buildShares = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          bars(SHARE_NAMES, [
            { name: 'variance share', values: r?.shares ?? SHARE_NAMES.map(() => 0), colour: slot(tk, 2) },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'term' },
          y: { label: 'share of the variance of f', limits: [0, 1] },
          legend: false,
        },
      ),
    [r, tk],
  )
  const buildH = useCallback(
    (fig: Figure) =>
      cartesian([bars(H_NAMES, [{ name: 'H²', values: r?.h ?? H_NAMES.map(() => 0), colour: slot(tk, 4) }])], {
        figure: fig,
        x: { label: 'feature (overall) or pair' },
        y: { label: 'Friedman H²', limits: [0, 1] },
        legend: false,
      }),
    [r, tk],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Interactions: H-statistics and the functional ANOVA"
      purpose="The functional ANOVA writes the model as a constant, main effects and pairwise surfaces, each averaging to zero over each of its features, so their variances divide the model's variance without overlap; Friedman's H² measures the share of a feature's or a pair's effect that is interaction. Together they show what a GAM's interaction term carries, and what an additive GAM cannot."
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · data and model" columns={3}>
            <NumberField
              label="interaction strength β"
              value={v.strength}
              onChange={(x) => set({ strength: x })}
              min={0}
              max={20}
              step={0.5}
            />
            <NumberField
              label="rows n"
              value={current.n}
              onChange={(x) => set({ n: x })}
              min={50}
              max={5000}
              step={50}
              integer
            />
            <NumberField
              label="seed"
              value={current.seed}
              onChange={(x) => set({ seed: x })}
              min={0}
              max={20}
              step={1}
              integer
            />
            <Select label="model" value={v.model} options={MODELS} onChange={(x: AnovaModel) => set({ model: x })} />
          </ControlPanel>
          <ControlPanel title="2 · main effect">
            <Choice label="feature" value={feature} options={MAIN} onChange={(x) => set({ feature: x })} />
          </ControlPanel>
          <FitRow
            label="3 · fit"
            fitted={fitted !== null}
            stale={stale}
            running={study.running}
            progress={study.progress}
            error={study.error}
            onFit={() => setFitted({ ...current })}
            status={`fitted ${shown.model === 'boosting' ? 'gradient boosting' : 'a GAM by penalised least squares (REML)'}${study.running ? ' · computing…' : ''}`}
          />
        </div>
      }
      readouts={SHARE_NAMES.map((name, k) => ({
        label: `variance share ${name}`,
        value: r ? fmt(r.shares[k] ?? Number.NaN, 2) : '—',
      }))}
      caption={`Data: omai-engine's additiveInteraction (seeded): ${shown.n} rows of three independent U(0, 1) features, y = 2 sin(2πx₁) + (e^{2x₂} − (e² − 1)/2) + 4(x₃ − ½)² − ⅓ + 4β(x₁ − ½)(x₂ − ½) + N(0, 0.2²). Press Train to fit the chosen model in a worker. Left: the chosen feature's main effect, the partial dependence over the 6³ product grid of midpoints (on a product background this is the functional ANOVA's first-order component), the same for the true regression function (ink) and, for a GAM, its own smooth term s(·) with the other features at ½, each centred. Middle: each component's share of the model's variance over that grid (Sobol-type indices from omai's functionalAnova); with β ≠ 0 the x₁x₂ share appears only for models that can represent it (ti adds the pure interaction surface to the smooths). Right: Friedman's H² on 60 rows, overall per feature and for each pair. Set β to 0 and every interaction measure falls to about zero.`}
    >
      <div className="grid w-full grid-cols-1 gap-3 md:grid-cols-[36fr_32fr_32fr]">
        <ResponsiveChart className="min-w-0" aspect={1.1} build={buildMain} />
        <ResponsiveChart className="min-w-0" aspect={1} build={buildShares} />
        <ResponsiveChart className="min-w-0" aspect={1} build={buildH} />
      </div>
    </FigureFrame>
  )
}
