/**
 * UI-kit figures for figure state (DESIGN.md §4), probes (§6), sliced jobs (§8a) and equations (§7). Each is a review
 * page for that building block, computed by omai-engine where there is maths to do.
 */
import { useCallback, useMemo, useState } from 'react'
import { grad } from 'omai-engine/autodiff'
import { type Distribution, laplace, normal, studentT } from 'omai-engine/dists'
import { keyFromPath } from 'omai-engine/random'
import { exp, item, mul, sin, square, sum, tensor, toFlat, type Value } from 'omai-engine/tensor'
import { cartesian, contours, heatmap, histogram, lines, points } from 'omai-render/charts'
import { extentOf, type Figure, niceRange, padRange, type Range } from 'omai-render/figure'
import { live, tex } from 'omai-render/maths'
import {
  Choice,
  ControlPanel,
  DraggableLine,
  DraggablePoints,
  Equation,
  FigureFrame,
  inBox,
  NumberField,
  Player,
  ResponsiveChart,
  Select,
  Toggle,
  useJob,
  usePlayback,
  useParams,
  useTokens,
  useHeldRange,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { ascent, density2, grid, type Vec2 } from '../plot/data'

/** Whole decades about the positive values, for a held log axis. */
const decades = (values: readonly number[]): Range => {
  const [lo, hi] = extentOf(values.filter((v) => v > 0)) ?? [0.1, 1]
  return [10 ** Math.floor(Math.log10(lo)), 10 ** Math.ceil(Math.log10(hi))]
}

// ── Figure state ─────────────────────────────────────────────────────────────────────────────────────────────────────

type Family = 'normal' | 'laplace' | 'student'
type DrawCount = '200' | '1000' | '5000'
const FAMILIES: readonly { value: Family; label: string }[] = [
  { value: 'normal', label: 'Normal' },
  { value: 'laplace', label: 'Laplace' },
  { value: 'student', label: 'Student t' },
]
/** Every family's parameters in one record, so each family keeps its values when you switch away and back. */
const STATE = {
  family: 'normal' as Family,
  normalMu: 0,
  normalSd: 1,
  laplaceMu: 0,
  laplaceB: 0.8,
  studentDf: 3,
  studentMu: 0,
  draws: false as boolean,
  n: '1000' as DrawCount,
  x0: 1,
  logY: false as boolean,
}
type State = typeof STATE
type ParamKey = 'normalMu' | 'normalSd' | 'laplaceMu' | 'laplaceB' | 'studentDf' | 'studentMu'
const PARAMS: Record<Family, readonly { key: ParamKey; label: string; min: number; max: number; integer?: boolean }[]> =
  {
    normal: [
      { key: 'normalMu', label: 'mean μ', min: -2, max: 2 },
      { key: 'normalSd', label: 'sd σ', min: 0.3, max: 2.5 },
    ],
    laplace: [
      { key: 'laplaceMu', label: 'location μ', min: -2, max: 2 },
      { key: 'laplaceB', label: 'scale b', min: 0.3, max: 2 },
    ],
    student: [
      { key: 'studentDf', label: 'degrees of freedom ν', min: 1, max: 30, integer: true },
      { key: 'studentMu', label: 'location μ', min: -2, max: 2 },
    ],
  }
const familyOf = (s: State): Distribution =>
  s.family === 'normal'
    ? normal(s.normalMu, s.normalSd)
    : s.family === 'laplace'
      ? laplace(s.laplaceMu, s.laplaceB)
      : studentT(s.studentDf, s.studentMu, 1)
const DENSITY_X = grid(-5, 5, 401)

/** One record of state: grouped rows, a reveal row, a setting, and a value placed on the chart; reset. */
export function FigureStateFigure() {
  const t = useTokens()
  const { values: s, set, reset, isDefault } = useParams(STATE)
  const dist = useMemo(() => familyOf(s), [s])
  const curve = useMemo(() => toFlat(dist.prob(DENSITY_X)), [dist])
  const draws = useMemo(
    () => (s.draws ? toFlat(dist.sample(keyFromPath(0, 'kit-state'), [Number(s.n)])) : null),
    [dist, s.draws, s.n],
  )
  const key = `${s.family}${s.logY}`
  const yRange = useHeldRange(s.logY ? decades(curve) : niceRange([0, extentOf(curve)?.[1] ?? 1]), key)
  const p0 = item(dist.prob(s.x0))
  // The values that differ from the defaults: what a URL would need to hold.
  const changed = (Object.keys(STATE) as (keyof State)[]).filter((k) => s[k] !== STATE[k])
  const label = FAMILIES.find((f) => f.value === s.family)?.label ?? s.family
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          ...(draws === null
            ? []
            : [histogram(draws, { bins: 50, range: [-5, 5], density: true, name: 'draws', colour: t.muted })]),
          lines([{ name: label, x: DENSITY_X, y: curve, colour: t.fg, width: 2 }]),
        ],
        {
          figure: fig,
          x: { label: 'x', limits: [-5, 5] },
          y: { label: 'p(x)', scale: s.logY ? 'log' : 'linear', limits: yRange },
        },
      ),
    [draws, curve, label, s.logY, yRange, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Figure state: one record, every binding"
      purpose="One useParams record gives the grouped controls, typed values, a handle on the chart and reset."
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · distribution" columns={3}>
            <Select label="family" value={s.family} options={FAMILIES} onChange={(family) => set({ family })} />
            {PARAMS[s.family].map((p) => (
              <NumberField
                key={p.key}
                label={p.label}
                value={s[p.key]}
                onChange={(v) => set({ [p.key]: v })}
                min={p.min}
                max={p.max}
                {...(p.integer === true ? { integer: true } : {})}
              />
            ))}
          </ControlPanel>
          <ControlPanel title="2 · reveal" columns={3}>
            <Toggle label="draws" value={s.draws} onChange={(d) => set({ draws: d })} />
            <Choice
              label="how many"
              value={s.n}
              onChange={(n) => set({ n })}
              options={['200', '1000', '5000'] as const}
            />
            <Toggle label="log density" value={s.logY} onChange={(logY) => set({ logY })} />
          </ControlPanel>
          {!isDefault && (
            <button
              type="button"
              className="self-start rounded-md border px-2 py-1 text-xs hover:bg-muted"
              onClick={() => reset()}
            >
              reset
            </button>
          )}
        </div>
      }
      readouts={[
        { label: 'x₀', value: formatNumber(s.x0) },
        { label: 'p(x₀)', value: formatNumber(p0) },
        {
          label: 'non-default values',
          value: changed.length ? changed.map((k) => `${k}=${String(s[k])}`).join(' & ') : 'none',
        },
      ]}
      caption="Drag the vertical line to move x₀ (it has no field: it is placed on the chart). Switch families and back: each keeps its values. The non-default values are what a URL would hold; the reset button appears once anything has moved and clears it all."
    >
      <ResponsiveChart
        aspect={720 / 280}
        narrowAspect={1.3}
        build={build}
        overlay={
          <DraggableLine axis="x" value={s.x0} onChange={(x0) => set({ x0 })} min={-5} max={5} step={0.01} label="x₀" />
        }
      />
    </FigureFrame>
  )
}

// ── Probes ───────────────────────────────────────────────────────────────────────────────────────────────────────────

const PROBE_X = grid(-4, 4, 401)
const damped =
  (w: number) =>
  (x: Value): Value =>
    mul(sin(mul(w, x)), exp(mul(-0.1, square(x))))

/** One position shared by a curve and its derivative: dragging it on either plot moves it on both. */
export function SharedProbeFigure() {
  const t = useTokens()
  const { values: v, set } = useParams({ omega: 1.5, x0: 1 })
  const { fy, dfy } = useMemo(() => {
    const f = damped(v.omega)
    const x = tensor(PROBE_X)
    return { fy: toFlat(f(x)), dfy: toFlat(grad((u: Value) => sum(f(u)))(x)) }
  }, [v.omega])
  const { f0, df0 } = useMemo(() => {
    const f = damped(v.omega)
    return { f0: item(f(tensor(v.x0))), df0: item(grad(f)(tensor(v.x0))) }
  }, [v.omega, v.x0])
  const dRange = useHeldRange(niceRange(padRange(extentOf(dfy) ?? [-1, 1], 0.04)))
  const buildF = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'f', x: PROBE_X, y: fy, colour: t.tab0 }]),
          points([{ name: 'f(x₀)', x: [v.x0], y: [f0], colour: t.tab0, size: 9 }]),
        ],
        { figure: fig, x: { limits: [-4, 4], show: false }, y: { label: 'f(x)' } },
      ),
    [fy, f0, v.x0, t],
  )
  const buildD = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'f′', x: PROBE_X, y: dfy, colour: t.tab1 }]),
          points([{ name: 'f′(x₀)', x: [v.x0], y: [df0], colour: t.tab1, size: 9 }]),
        ],
        { figure: fig, x: { label: 'x', limits: [-4, 4] }, y: { label: 'f′(x)', limits: dRange } },
      ),
    [dfy, df0, v.x0, dRange, t],
  )
  const handle = (
    <DraggableLine axis="x" value={v.x0} onChange={(x0) => set({ x0 })} min={-4} max={4} step={0.01} label="x₀" />
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A shared position on every plot that shows its coordinate"
      purpose="x₀ is figure state with a place on the chart: dragging it on either plot moves it on both."
      controls={
        <NumberField label="frequency ω" value={v.omega} onChange={(omega) => set({ omega })} min={0.5} max={3} />
      }
      readouts={[
        { label: 'x₀', value: formatNumber(v.x0) },
        { label: 'f(x₀)', value: formatNumber(f0) },
        { label: 'f′(x₀)', value: formatNumber(df0) },
      ]}
      caption="Drag the line on the top or the bottom plot; the dots mark f and f′ at x₀. f′ comes from omai-engine's grad; its axis only grows as ω changes. Hovering either plot shows the pointer on both."
    >
      <div className="flex flex-col gap-1">
        <ResponsiveChart aspect={720 / 200} narrowAspect={2} build={buildF} group="kit-probe" overlay={handle} />
        <ResponsiveChart aspect={720 / 200} narrowAspect={2} build={buildD} group="kit-probe" overlay={handle} />
      </div>
    </FigureFrame>
  )
}

const HX = grid(-3.5, 3.5, 71)
const FIELD = HX.map((yv) => HX.map((xv) => density2(xv, yv)))

/** Click-to-set on a heatmap: a point, the conditional slice through it, and its values. */
export function RasterProbeFigure() {
  const t = useTokens()
  const [q, setQ] = useState<Vec2>([0.4, -0.6])
  const slice = useMemo(() => HX.map((yv) => density2(q[0], yv)), [q])
  const value = density2(q[0], q[1])
  const sRange = useHeldRange(niceRange([0, extentOf(slice)?.[1] ?? 1]))
  const surface = useMemo(
    () => [
      heatmap(FIELD, { x: HX, y: HX, ramp: 'blues', label: 'density' }),
      contours(FIELD, { x: HX, y: HX, levels: [0.2, 0.4, 0.6], colour: t.fg, width: 1, labels: false }),
    ],
    [t],
  )
  const buildField = useCallback(
    (fig: Figure) =>
      cartesian(surface, {
        figure: fig,
        x: { label: 'x₁', limits: [-3.5, 3.5] },
        y: { label: 'x₂', limits: [-3.5, 3.5] },
      }),
    [surface],
  )
  const buildSlice = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'slice', x: slice, y: HX, colour: t.tab1 }]),
          points([{ name: 'p at the point', x: [value], y: [q[1]], colour: t.tab1, size: 9 }]),
        ],
        {
          figure: fig,
          legend: false,
          x: { label: 'p(x₁, x₂) at x₁', limits: sRange },
          y: { limits: [-3.5, 3.5], show: false },
        },
      ),
    [slice, value, q, sRange, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A point on a heatmap: press anywhere to query"
      purpose="A point on a heatmap is the conditioning query: the slice at x₁ is drawn beside it, on the same x₂ range."
      readouts={[
        { label: 'x₁', value: formatNumber(q[0]) },
        { label: 'x₂', value: formatNumber(q[1]) },
        { label: 'p(x₁, x₂)', value: formatNumber(value) },
      ]}
      caption="Press anywhere on the heatmap: the point jumps there and follows the pointer until release (DraggablePoints with place). The slice on the right is the density along x₂ at the point's x₁; its dot is the value at the point. Drag the line on the slice to move x₂ alone."
    >
      <div className="grid grid-cols-[3fr_1.2fr] gap-1">
        <ResponsiveChart
          aspect={1.1}
          build={buildField}
          overlay={
            <DraggablePoints
              points={[q]}
              onChange={(p) => {
                const r = p[0]
                if (r) setQ([r[0], r[1]])
              }}
              place
              constrain={inBox([-3.5, 3.5], [-3.5, 3.5])}
              colour={t.fg}
              labels={['query']}
            />
          }
        />
        <ResponsiveChart
          aspect={0.45}
          build={buildSlice}
          overlay={
            <DraggableLine
              axis="y"
              value={q[1]}
              onChange={(y) => setQ([q[0], y])}
              min={-3.5}
              max={3.5}
              step={0.01}
              label="x₂"
            />
          }
        />
      </div>
    </FigureFrame>
  )
}

// ── Sliced jobs ──────────────────────────────────────────────────────────────────────────────────────────────────────

type Scheduling = 'job' | 'memo'
type Path = { x: number[]; y: number[]; ms: number }

/**
 * Gradient ascent from `start` in `steps` small fixed steps (omai-engine's gradient descent on the negative density),
 * keeping about 200 points: deliberately expensive, to stand for a derived layer that costs more than a frame. The
 * total distance does not depend on `steps` (the rate is 1200 / steps).
 */
function* expensivePath(start: Vec2, steps: number): Generator<number, Path> {
  const t0 = performance.now()
  const path = yield* ascent(start, 1200 / steps, steps, Math.max(1, Math.floor(steps / 200)))
  return { ...path, ms: performance.now() - t0 }
}
function runPath(start: Vec2, steps: number): Path {
  const run = expensivePath(start, steps)
  for (;;) {
    const next = run.next()
    if (next.done === true) return next.value
  }
}

/** An expensive derived path under a draggable start: a sliced job against a plain memo, measured. */
export function SchedulerFigure() {
  const t = useTokens()
  const { values: v, set } = useParams({ mode: 'job' as Scheduling, steps: 5000 })
  const [start, setStart] = useState<Vec2>([2.2, 2.4])
  const memo = useMemo(() => (v.mode === 'memo' ? runPath(start, v.steps) : undefined), [v.mode, start, v.steps])
  const stages = useMemo(
    () => [{ name: 'ascent', run: () => (v.mode === 'job' ? expensivePath(start, v.steps) : undefined) }],
    [v.mode, start, v.steps],
  )
  const job = useJob<Path | undefined>({ stages, inputs: [v.mode, start, v.steps] })
  // Keep the last finished path on show while a new one runs, faded.
  const [shown, setShown] = useState<Path | undefined>(undefined)
  if (job.phase === 'done' && job.result !== undefined && job.result !== shown) setShown(job.result)
  const path = v.mode === 'memo' ? memo : shown
  const stale = v.mode === 'job' && job.phase === 'running'
  const surface = useMemo(() => heatmap(FIELD, { x: HX, y: HX, ramp: 'blues', label: 'density', opacity: 0.85 }), [])
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          surface,
          ...(path === undefined
            ? []
            : [
                lines([
                  { name: 'ascent path', x: path.x, y: path.y, colour: t.tab1, width: 2.5, opacity: stale ? 0.35 : 1 },
                ]),
              ]),
        ],
        { figure: fig, x: { label: 'x₁', limits: [-3.5, 3.5] }, y: { label: 'x₂', limits: [-3.5, 3.5] } },
      ),
    [surface, path, stale, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="useJob: an expensive layer during a drag"
      purpose="The handle moves on every pointer event; the derived path follows as fast as it can be computed, faded while it lags."
      controls={
        <>
          <Select
            label="scheduling"
            value={v.mode}
            onChange={(mode) => set({ mode })}
            options={[
              { value: 'job', label: 'useJob: sliced generator' },
              { value: 'memo', label: 'useMemo, no scheduler' },
            ]}
          />
          <NumberField
            label="steps per path (cost)"
            value={v.steps}
            onChange={(steps) => set({ steps })}
            integer
            min={1}
            ladder={[500, 2000, 5000, 20000]}
          />
        </>
      }
      readouts={[
        { label: 'last run', value: path === undefined ? '—' : `${path.ms.toFixed(1)} ms` },
        { label: 'job', value: v.mode === 'memo' ? '— (in render)' : job.phase },
        { label: 'progress', value: v.mode === 'memo' ? '—' : `${Math.round(job.progress * 100)}%` },
        { label: 'stale now', value: stale ? 'yes' : 'no' },
      ]}
      caption="Drag the start point. With 5000 steps a path takes longer than a frame: under useJob the generator runs in slices of about 8 ms, so the start point keeps up and the path catches up (faded while it lags); under useMemo every pointer move waits for the path."
    >
      <ResponsiveChart
        aspect={720 / 400}
        narrowAspect={1}
        build={build}
        overlay={
          <DraggablePoints
            points={[start]}
            onChange={(p) => {
              const q = p[0]
              if (q) setStart([q[0], q[1]])
            }}
            constrain={inBox([-3.5, 3.5], [-3.5, 3.5])}
            colour={t.fg}
            labels={['start']}
          />
        }
      />
    </FigureFrame>
  )
}

// ── Equations ────────────────────────────────────────────────────────────────────────────────────────────────────────

/** The normal density at a point, with the parameters and the result substituted live. */
export function EquationFigure() {
  const t = useTokens()
  const { values: v, set } = useParams({ mu: 0, sigma: 1, x0: 1 })
  const dist = useMemo(() => normal(v.mu, v.sigma), [v.mu, v.sigma])
  const curve = useMemo(() => toFlat(dist.prob(DENSITY_X)), [dist])
  const yRange = useHeldRange(niceRange([0, extentOf(curve)?.[1] ?? 1]))
  const p = item(dist.prob(v.x0))
  const zScore = (v.x0 - v.mu) / v.sigma
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'N(μ, σ²)', x: DENSITY_X, y: curve, colour: t.tab0 }]),
          points([{ name: 'p(x₀)', x: [v.x0], y: [p], colour: t.fg, size: 9 }]),
        ],
        { figure: fig, x: { label: 'x', limits: [-5, 5] }, y: { label: 'p(x)', limits: yRange } },
      ),
    [curve, v.x0, p, yRange, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Equation: the density at x₀ with live values"
      purpose="The equation shows the formula with the current numbers in it, so each control's effect reads as arithmetic."
      controls={
        <div className="flex w-full flex-col gap-3">
          <Equation>
            {tex`p(${live(v.x0, { digits: 3 })}) = \frac{1}{${live(v.sigma, { digits: 3 })} \cdot \sqrt{2\pi}} \exp\!\Big(-\tfrac12 \big(${live(zScore, { digits: 3 })}\big)^2\Big) = ${live(p, { digits: 4, strong: true })}`}
          </Equation>
          <div className="flex flex-wrap items-end gap-3">
            <NumberField label="mean μ" value={v.mu} onChange={(mu) => set({ mu })} min={-2} max={2} />
            <NumberField label="sd σ" value={v.sigma} onChange={(sigma) => set({ sigma })} min={0.3} max={2.5} />
          </div>
        </div>
      }
      caption="Drag x₀ or move μ and σ: the highlighted numbers in the equation are the live values; z = (x₀ − μ)/σ."
    >
      <ResponsiveChart
        aspect={720 / 280}
        narrowAspect={1.3}
        build={build}
        overlay={
          <DraggableLine axis="x" value={v.x0} onChange={(x0) => set({ x0 })} min={-4} max={4} step={0.01} label="x₀" />
        }
      />
    </FigureFrame>
  )
}

/** The chain rule for f(x) = sin(x²), one assignment per step, played. */
export function EquationStepsFigure() {
  const { values: v, set } = useParams({ x: 0.8 })
  const pb = usePlayback(4, { fps: 1 })
  const u = v.x ** 2
  const f = Math.sin(u)
  const du = 2 * v.x
  const dv = Math.cos(u)
  const steps = [
    {
      tex: tex`u = x^2 = ${live(v.x, { digits: 3 })}^2 = ${live(u, { digits: 4 })}`,
      note: 'Forward: square the input.',
    },
    { tex: tex`f = \sin u = \sin ${live(u, { digits: 4 })} = ${live(f, { digits: 4 })}`, note: 'Forward: the output.' },
    {
      tex: tex`\frac{\partial f}{\partial u} = \cos u = ${live(dv, { digits: 4 })}`,
      note: 'Backward: the local derivative of sin.',
    },
    {
      tex: tex`\frac{df}{dx} = \frac{\partial f}{\partial u}\,\frac{du}{dx} = ${live(dv, { digits: 4 })} \cdot ${live(du, { digits: 4 })} = ${live(dv * du, { digits: 4, strong: true })}`,
      note: 'Backward: the chain rule multiplies the local derivatives.',
    },
  ]
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Equation steps: the chain rule, one assignment at a time"
      purpose="A walkthrough is a sequence of equations driven by a Player; the earlier steps stay visible, faded."
      playback={pb}
      controls={
        <div className="flex w-full flex-col gap-3">
          <Player controller={pb} stamp={(k) => `step ${k + 1} of ${steps.length}`} />
          <NumberField label="input x" value={v.x} onChange={(x) => set({ x })} min={-2} max={2} />
        </div>
      }
      caption="Play or step through the forward and backward passes; move x and every step updates."
    >
      <ol className="flex flex-col gap-2">
        {steps.slice(0, pb.frame + 1).map((s, k) => (
          <li key={k} className="flex flex-wrap items-center gap-x-4" style={{ opacity: k === pb.frame ? 1 : 0.45 }}>
            <Equation align="left">{s.tex}</Equation>
            <span className="text-xs text-muted-foreground">{s.note}</span>
          </li>
        ))}
      </ol>
    </FigureFrame>
  )
}
