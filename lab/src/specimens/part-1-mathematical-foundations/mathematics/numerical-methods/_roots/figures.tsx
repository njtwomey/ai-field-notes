/**
 * Specimens of omai-engine's root finders (numerics/roots): bracketing methods (bisection, Ridders, TOMS 748, Brent) and
 * open ones (secant, Newton) as steppable algorithms, their orders of convergence, polynomial roots of Wilkinson's
 * polynomial (numerics/polynomial) and fixed-point iteration with relaxation.
 */
import {
  bisectAlgorithm,
  brentqAlgorithm,
  fixedPointAlgorithm,
  newtonAlgorithm,
  ridderAlgorithm,
  secantAlgorithm,
  toms748Algorithm,
  type RootState,
} from 'omai-engine/numerics/roots'
import { polyFromRoots, polyroots } from 'omai-engine/numerics/polynomial'
import { tensor, toFlat, type Value } from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'
import { slot } from '@lab/kit/plot/data'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  alongAxis,
  chain,
  DraggableLine,
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  Player,
  Readouts,
  ResponsiveChart,
  Select,
  Toggle,
  useParams,
  usePlayback,
  useTokens,
  type ReadoutItem,
  useHeldRange,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { useCallback, useEffect, useMemo, useState, type ReactNode } from 'react'

// ---------------------------------------------------------------------------------------------------------------------
// Scalar test equations with a bracket, a derivative and the root.

type Equation = {
  value: string
  label: string
  f: (x: number) => number
  df: (x: number) => number
  lo: number
  hi: number
  root: number
}

const EQUATIONS: Equation[] = [
  {
    value: 'cubic',
    label: 'x³ − 2x − 5 (Newton’s example)',
    f: (x) => x ** 3 - 2 * x - 5,
    df: (x) => 3 * x * x - 2,
    lo: 1,
    hi: 3,
    root: 2.0945514815423265,
  },
  {
    value: 'cos',
    label: 'cos x − x',
    f: (x) => Math.cos(x) - x,
    df: (x) => -Math.sin(x) - 1,
    lo: 0,
    hi: 1.5,
    root: 0.7390851332151607,
  },
  {
    value: 'flat',
    label: 'x·eˣ − 1 on a wide bracket',
    f: (x) => x * Math.exp(x) - 1,
    df: (x) => (x + 1) * Math.exp(x),
    lo: -1,
    hi: 4,
    root: 0.5671432904097838,
  },
  {
    value: 'steep',
    label: 'x¹⁰ − 1 (steep on one side)',
    f: (x) => x ** 10 - 1,
    df: (x) => 10 * x ** 9,
    lo: 0,
    hi: 1.3,
    root: 1,
  },
]

type RootMethod = 'bisection' | 'ridders' | 'toms748' | 'brent' | 'secant' | 'newton'
const ROOT_METHODS: { value: RootMethod; label: string; slot: number }[] = [
  { value: 'bisection', label: 'bisection', slot: 0 },
  { value: 'ridders', label: 'Ridders', slot: 1 },
  { value: 'toms748', label: 'TOMS 748', slot: 2 },
  { value: 'brent', label: 'Brent', slot: 3 },
  { value: 'secant', label: 'secant', slot: 4 },
  { value: 'newton', label: 'Newton', slot: 5 },
]

/** Every state of one root finder on one equation, from the start to its stop (at most `steps` steps). */
function runRoot(method: RootMethod, eq: Equation, steps = 60): RootState[] {
  const opts = { maxIterations: steps }
  const alg =
    method === 'bisection'
      ? bisectAlgorithm(eq.f, eq.lo, eq.hi, opts)
      : method === 'ridders'
        ? ridderAlgorithm(eq.f, eq.lo, eq.hi, opts)
        : method === 'toms748'
          ? toms748Algorithm(eq.f, eq.lo, eq.hi, opts)
          : method === 'brent'
            ? brentqAlgorithm(eq.f, eq.lo, eq.hi, opts)
            : method === 'secant'
              ? secantAlgorithm(eq.f, eq.hi, eq.hi - 0.1 * (eq.hi - eq.lo), opts)
              : newtonAlgorithm(eq.f, eq.hi, { ...opts, fprime: eq.df })
  return Array.from(iterate(alg, { maxSteps: steps }), (s) => s.state)
}

/** f at a state's estimate (Newton's first state has not evaluated f yet). */
const fAt = (eq: Equation, s: RootState) => s.fx ?? eq.f(s.x)

const EQUATION_OPTIONS = EQUATIONS.map(({ value, label }) => ({ value, label }))
const METHOD_OPTIONS = ROOT_METHODS.map(({ value, label }) => ({ value, label }))
const findEquation = (value: string) => EQUATIONS.find((e) => e.value === value) ?? EQUATIONS[0]!

/** Positive values only (a log axis cannot show zeros or negatives). */
const positive = (v: number) => (v > 0 && Number.isFinite(v) ? v : Number.NaN)

/**
 * A run as one walk-through: a player over its states (opening at step 0), a picture of the state at the current
 * step, the chosen series against the step with a cursor that can be dragged, and the values at the cursor.
 */
function TraceView({
  series,
  show,
  picture,
  extra,
  id,
}: {
  series: Record<string, number[]>
  show: readonly string[]
  picture?: (position: number) => ReactNode
  extra?: (position: number) => ReadoutItem[]
  id: string
}) {
  const t = useTokens()
  const names = Object.keys(series)
  const [shown, setShown] = useState<readonly string[]>(show)
  const [logY, setLogY] = useState(true)
  const count = Math.max(1, series[names[0] ?? '']?.length ?? 1)
  const pb = usePlayback(count, { fps: 60 })
  const { pause, seek: seekFrame } = pb
  useEffect(() => {
    pause()
    seekFrame(0)
  }, [series, pause, seekFrame])
  const position = Math.min(pb.frame, count - 1)
  const steps = useMemo(() => Array.from({ length: count }, (_, k) => k), [count])
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        shown.map((name) =>
          lines([
            {
              name,
              x: steps,
              y: logY ? (series[name] ?? []).map(positive) : (series[name] ?? []),
              colour: slot(t, names.indexOf(name)),
              markers: true,
            },
          ]),
        ),
        {
          figure: fig,
          x: { label: 'step', limits: [0, Math.max(1, count - 1)] },
          y: { label: shown.length === 1 ? shown[0] : 'value', scale: logY ? 'log' : 'linear' },
        },
      ),
    [series, shown, logY, count, steps, names, t],
  )
  const items: ReadoutItem[] = [
    { label: 'step', value: String(position) },
    ...names.map((name) => ({ label: name, value: formatNumber(series[name]?.[position] ?? Number.NaN) })),
    ...(extra?.(position) ?? []),
  ]
  return (
    <div className="flex flex-col gap-2">
      <Player controller={pb} stamp={(f) => `step ${Math.min(f, count - 1)} of ${count - 1}`} />
      {picture?.(position)}
      <div className="flex flex-wrap gap-2">
        {names.map((name) => (
          <Toggle
            key={name}
            label={name}
            value={shown.includes(name)}
            onChange={(on) =>
              setShown(on ? names.filter((n) => n === name || shown.includes(n)) : shown.filter((n) => n !== name))
            }
            width="auto"
          />
        ))}
        <Toggle label="log scale" value={logY} onChange={setLogY} width="auto" />
      </div>
      <ResponsiveChart
        aspect={720 / 220}
        narrowAspect={1.6}
        build={build}
        group={id}
        overlay={
          <DraggableLine
            axis="x"
            value={position}
            onChange={(s) => seekFrame(Math.max(0, Math.min(count - 1, Math.round(s))))}
            min={0}
            max={count - 1}
            step={1}
            label="step"
          />
        }
      />
      <Readouts items={items} />
    </div>
  )
}

// ---------------------------------------------------------------------------------------------------------------------
// 1. Root-finding steps.

/** The secant's two points or Newton's tangent point whose line's zero is the next estimate, else nothing. */
function modelLine(
  eq: Equation,
  s: RootState,
  next: RootState | undefined,
): { name: string; x: number[]; y: number[] } | null {
  if (next === undefined) return null
  if (next.rule === 'newton') return { name: 'tangent', x: [s.x, next.x], y: [fAt(eq, s), 0] }
  const inner = s.internal
  if (next.rule === 'secant' && inner !== null && typeof inner === 'object' && 'p0' in inner && 'q0' in inner) {
    const p0 = Number(inner.p0)
    const q0 = Number(inner.q0)
    if (Number.isFinite(p0) && Number.isFinite(q0)) return { name: 'secant', x: [p0, next.x], y: [q0, 0] }
  }
  return null
}

/** f with the current estimate, the bracket on the axis and the line whose zero is the next estimate. */
function RootPicture({ eq, s, next }: { eq: Equation; s: RootState; next?: RootState }) {
  const t = useTokens()
  const curve = useMemo(() => {
    const pad = 0.1 * (eq.hi - eq.lo)
    const xs = Array.from({ length: 300 }, (_, i) => eq.lo - pad + ((eq.hi - eq.lo + 2 * pad) * i) / 299)
    return { x: xs, y: xs.map(eq.f), lo: eq.lo - pad, hi: eq.hi + pad }
  }, [eq])
  const line = modelLine(eq, s, next)
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ x: [curve.lo, curve.hi], y: [0, 0], colour: t.muted, width: 1 }]),
          lines([{ name: 'f', x: curve.x, y: curve.y, colour: slot(t, 0) }]),
          ...(s.lo !== null && s.hi !== null
            ? [lines([{ name: 'bracket', x: [s.lo, s.hi], y: [0, 0], colour: slot(t, 3), width: 6 }])]
            : []),
          ...(line ? [lines([{ name: line.name, x: line.x, y: line.y, colour: slot(t, 2), dash: 'dashed' }])] : []),
          points([{ name: 'estimate', x: [s.x], y: [fAt(eq, s)], colour: t.fg, size: 9 }]),
        ],
        { figure: fig, x: { label: 'x', limits: [curve.lo, curve.hi] }, y: { label: 'f(x)' } },
      ),
    [curve, s, line, t],
  )
  return <ResponsiveChart aspect={720 / 260} narrowAspect={1.4} build={build} />
}

export function RootStepsSpecimen() {
  const { values: v, set } = useParams({ which: 'cubic' as string, method: 'brent' as RootMethod })
  const eq = findEquation(v.which)
  const states = useMemo(() => runRoot(v.method, eq), [v.method, eq])
  const series = useMemo(
    () => ({
      x: states.map((s) => s.x),
      '|f(x)|': states.map((s) => Math.abs(fAt(eq, s))),
      '|x − root|': states.map((s) => Math.abs(s.x - eq.root)),
      evaluations: states.map((s) => s.history.length),
    }),
    [states, eq],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      exportFormats={[]}
      title="Root-finding steps"
      purpose="Each root finder replaces its estimate by the zero of a simple model of f: the bracket's midpoint, a secant through two points, an interpolant through three, or the tangent at one."
      controls={
        <>
          <Select label="equation" value={v.which} options={EQUATION_OPTIONS} onChange={(which) => set({ which })} />
          <Select label="method" value={v.method} options={METHOD_OPTIONS} onChange={(method) => set({ method })} />
        </>
      }
      caption="Play from step 0. The current estimate (ink) on f, the bracket (the thick bar on the axis) for the bracketing methods, and the dashed secant or tangent whose zero gives the next estimate. Ridders fits an exponential through the bracket ends and midpoint; TOMS 748 interpolates by inverse cubics and keeps the bracket shrinking. The 'step rule' readout names the kind of step each method took (Brent mixes secant, inverse quadratic and bisection steps)."
    >
      <TraceView
        id="roots-steps"
        series={series}
        show={['|f(x)|']}
        picture={(position) => {
          const s = states[position]
          return s ? <RootPicture eq={eq} s={s} next={states[position + 1]} /> : null
        }}
        extra={(position) => [{ label: 'step rule', value: states[position]?.rule ?? '' }]}
      />
    </FigureFrame>
  )
}

// ---------------------------------------------------------------------------------------------------------------------
// 2. Orders of convergence.

export function ConvergenceOrderSpecimen() {
  const t = useTokens()
  const { values: v, set } = useParams({ which: 'cubic' as string })
  const eq = findEquation(v.which)
  const runs = useMemo(
    () =>
      ROOT_METHODS.map((m) => {
        const states = runRoot(m.value, eq, 80)
        return {
          ...m,
          // The evaluations of f so far: the length of the state's history of (x, f(x)) pairs.
          last: states.at(-1)?.history.length ?? 0,
          x: states.map((s) => s.history.length),
          y: states.map((s) => Math.max(Math.abs(s.x - eq.root), 1e-17)),
        }
      }),
    [eq],
  )
  const build = useCallback(
    (fig: Figure) =>
      cartesian([lines(runs.map((r) => ({ name: r.label, x: r.x, y: r.y, colour: slot(t, r.slot), markers: true })))], {
        figure: fig,
        x: { label: 'evaluations', limits: [0, 60] },
        y: { label: '|x − root|', scale: 'log', limits: [1e-17, 10] },
      }),
    [runs, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Orders of convergence"
      purpose="The error per evaluation of f falls linearly for bisection, with order 1.618 for the secant method and order 2 for Newton: on a log scale the curves are a line, then steeper and steeper drops."
      controls={
        <Select label="equation" value={v.which} options={EQUATION_OPTIONS} onChange={(which) => set({ which })} />
      }
      readouts={runs.map(({ label, last }) => ({ label, value: `${last} evaluations` }))}
      caption="Error against evaluations of f, on held axes. Newton counts one evaluation of f and f′ together per step. Ridders spends two evaluations per step (order √2 per evaluation); Brent and TOMS 748 are usually superlinear while keeping a bracket. Errors below 10⁻¹⁷ are drawn at 10⁻¹⁷."
    >
      <ResponsiveChart aspect={720 / 320} narrowAspect={1.2} build={build} />
    </FigureFrame>
  )
}

// ---------------------------------------------------------------------------------------------------------------------
// 3. Polynomial roots: Wilkinson's perturbation.

export function WilkinsonSpecimen() {
  const t = useTokens()
  const { values: v, set } = useParams({ n: 20, logEps: -7 })
  const { n, logEps } = v
  const { exact, perturbed } = useMemo(() => {
    // Coefficients of ∏ (x − k), k = 1…n, lowest degree first (c[n] = 1 is the coefficient of xⁿ).
    const c = toFlat(polyFromRoots(Array.from({ length: n }, (_, k) => k + 1)))
    // polyroots: the eigenvalues of the companion matrix.
    const e = polyroots(c)
    const d = [...c]
    d[n - 1] = (d[n - 1] ?? 0) - 10 ** logEps // Wilkinson (1959) perturbed the x¹⁹ coefficient by 2⁻²³.
    const p = polyroots(d)
    return {
      exact: { x: toFlat(e.re), y: toFlat(e.im) },
      perturbed: { x: toFlat(p.re), y: toFlat(p.im) },
    }
  }, [n, logEps])
  const maxImag = Math.max(...perturbed.y.map(Math.abs))
  const xFit = useMemo((): [number, number] => {
    const all = [...exact.x, ...perturbed.x]
    return [Math.min(...all) - 0.5, Math.max(...all) + 0.5]
  }, [exact, perturbed])
  const yFit = useMemo((): [number, number] => {
    const m = Math.max(0.5, ...perturbed.y.map(Math.abs), ...exact.y.map(Math.abs)) * 1.1
    return [-m, m]
  }, [exact, perturbed])
  const xRange = useHeldRange(xFit, String(n))
  const yRange = useHeldRange(yFit, String(n))
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([{ name: 'roots of ∏(x − k)', x: exact.x, y: exact.y, colour: slot(t, 0) }]),
          points([{ name: 'perturbed roots', x: perturbed.x, y: perturbed.y, colour: slot(t, 1) }]),
        ],
        {
          figure: fig,
          x: { label: 'real part', limits: xRange },
          y: { label: 'imaginary part', limits: yRange },
        },
      ),
    [exact, perturbed, xRange, yRange, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Roots of Wilkinson's polynomial"
      purpose="The roots of ∏(x − k) are ill conditioned: changing one coefficient by 10⁻⁷ sends half of the 20 roots into the complex plane."
      controls={
        <>
          <NumberField label="degree n" value={n} onChange={(m) => set({ n: m })} min={4} max={24} step={1} integer />
          <NumberField
            label="log₁₀ ε (perturbation of the xⁿ⁻¹ coefficient)"
            value={logEps}
            onChange={(e) => set({ logEps: e })}
            min={-14}
            max={-2}
            step={0.5}
          />
        </>
      }
      readouts={[{ label: 'largest |imaginary part|', value: maxImag.toPrecision(3) }]}
      caption="The roots of ∏(x − k), k = 1…n, from polyroots (companion-matrix eigenvalues), before and after changing the coefficient of xⁿ⁻¹ by ε. Slide ε down to 10⁻¹⁴ and the perturbed roots return to the real axis; lower the degree and much larger changes are harmless."
    >
      <ResponsiveChart aspect={720 / 300} narrowAspect={1.2} build={build} />
    </FigureFrame>
  )
}

// ---------------------------------------------------------------------------------------------------------------------
// 4. Fixed-point iteration with diagnostics.

const MAPS = [
  { value: 'cos', label: 'g(x) = cos x', g: (x: number) => Math.cos(x), range: [0, 1.6] as [number, number] },
  {
    value: 'logistic',
    label: 'g(x) = 3.2·x(1 − x)',
    g: (x: number) => 3.2 * x * (1 - x),
    range: [0, 1] as [number, number],
  },
  { value: 'sqrt', label: 'g(x) = √(x + 2)', g: (x: number) => Math.sqrt(x + 2), range: [0, 3] as [number, number] },
]
type FixedMap = (typeof MAPS)[number]
const MAP_OPTIONS = MAPS.map(({ value, label }) => ({ value, label }))

/** The cobweb up to the current step over the relaxed map and y = x; the start is dragged along the x axis. */
function Cobweb({
  map,
  omega,
  xs,
  x0,
  onStart,
}: {
  map: FixedMap
  omega: number
  xs: number[]
  x0: number
  onStart: (x0: number) => void
}) {
  const t = useTokens()
  const curve = useMemo(() => {
    const [a, b] = map.range
    const x = Array.from({ length: 200 }, (_, i) => a + ((b - a) * i) / 199)
    return { x, g: x.map((v) => (1 - omega) * v + omega * map.g(v)) }
  }, [map, omega])
  const web = useMemo(() => {
    const cx: number[] = []
    const cy: number[] = []
    xs.forEach((x, k) => {
      if (k === 0) {
        cx.push(x)
        cy.push(0)
      }
      const next = xs[k + 1]
      if (next === undefined) return
      cx.push(x, next)
      cy.push(next, next)
    })
    return { x: cx, y: cy }
  }, [xs])
  const last = xs[xs.length - 1] ?? x0
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'y = x', x: curve.x, y: curve.x, colour: t.muted },
            { name: 'relaxed map', x: curve.x, y: curve.g, colour: slot(t, 0) },
            { name: 'cobweb', x: web.x, y: web.y, colour: slot(t, 1) },
          ]),
          points([{ name: 'x_t', x: [last], y: [last], colour: t.fg, size: 9 }]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: 'x', limits: map.range },
          y: { label: 'next x', limits: map.range },
        },
      ),
    [curve, web, last, map, t],
  )
  return (
    <ResponsiveChart
      aspect={1.6}
      narrowAspect={1}
      build={build}
      overlay={
        <DraggablePoints
          points={[[x0, 0]]}
          onChange={(p) => {
            const q = p[0]
            if (q) onStart(Number(q[0].toFixed(3)))
          }}
          constrain={chain(alongAxis('y', 0), inBox(map.range, map.range))}
          colour={t.fg}
          labels={['x₀']}
        />
      }
    />
  )
}

export function FixedPointSpecimen() {
  const { values: v, set } = useParams({ which: 'cos' as string, omega: 1, x0: 0.2 })
  const map = MAPS.find((m) => m.value === v.which) ?? MAPS[0]!
  const omega = v.omega
  const x0 = Math.min(Math.max(v.x0, map.range[0]), map.range[1])
  const series = useMemo(() => {
    // The relaxed map g_ω(x) = (1 − ω)x + ω g(x), iterated plainly.
    const relaxed = (x: Value) => tensor(toFlat(x).map((u) => (1 - omega) * u + omega * map.g(u)))
    const alg = fixedPointAlgorithm(relaxed, [x0], { method: 'iteration', maxIterations: 80 })
    const xs = Array.from(iterate(alg, { maxSteps: 80 }), (s) => s.state.x[0] ?? Number.NaN)
    // The diagnostics from the iterates: residual |g_ω(x) − x| = |x_{t+1} − x_t|, the observed contraction
    // |Δx_t| / |Δx_{t−1}| and the a-posteriori bound q/(1 − q)·|Δx_t| on the distance to the fixed point.
    const step = xs.map((x) => Math.abs((1 - omega) * x + omega * map.g(x) - x))
    const contraction = step.map((d, k) => (k === 0 ? Number.NaN : d / (step[k - 1] ?? Number.NaN)))
    const bound = step.map((d, k) => {
      const q = contraction[k] ?? Number.NaN
      return q < 1 ? (q / (1 - q)) * d : Number.NaN
    })
    return { x: xs, '|g(x) − x|': step, contraction, 'error bound': bound }
  }, [map, omega, x0])
  return (
    <FigureFrame
      width="fill"
      height="auto"
      exportFormats={[]}
      title="Fixed-point iteration"
      purpose="x ← g(x) converges when |g′| < 1 at the fixed point, at that rate; relaxation x ← (1 − ω)x + ω g(x) changes the rate and can make a repelling fixed point attracting."
      controls={
        <>
          <Select label="map" value={v.which} options={MAP_OPTIONS} onChange={(which) => set({ which })} />
          <NumberField label="relaxation ω" value={omega} onChange={(w) => set({ omega: w })} min={0.1} max={1.5} />
          <NumberField label="start x₀" value={v.x0} onChange={(s) => set({ x0: s })} min={0} max={3} />
        </>
      }
      caption="Play from step 0 to draw the cobweb; drag x₀ along the x axis (or type it). The observed contraction ‖Δx_t‖/‖Δx_{t−1}‖ estimates |g′| at the fixed point. For 3.2·x(1 − x) the fixed point is repelling (|g′| = 1.2) and the iterates settle on a 2-cycle; set ω below about 0.9 and it attracts."
    >
      <TraceView
        id="roots-fixed-point"
        series={series}
        show={['|g(x) − x|', 'contraction']}
        picture={(position) => (
          <Cobweb
            map={map}
            omega={omega}
            xs={series.x.slice(0, position + 1)}
            x0={x0}
            onStart={(s) => set({ x0: s })}
          />
        )}
      />
    </FigureFrame>
  )
}
