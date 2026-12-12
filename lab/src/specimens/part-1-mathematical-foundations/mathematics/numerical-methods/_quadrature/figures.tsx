/**
 * Specimens of omai-engine's quadrature (numerics/quadrature): sample-based Newton–Cotes rules, Gauss–Legendre,
 * Romberg and adaptive Gauss–Kronrod against the number of evaluations, the adaptive subdivision as a steppable
 * algorithm, Monte Carlo against randomised quasi–Monte Carlo, Gaussian nodes and weights, and infinite limits.
 */
import {
  fixedQuad,
  gaussHermite,
  gaussLaguerre,
  gaussLegendre,
  monteCarlo,
  quad,
  quadAlgorithm,
  quasiMonteCarlo,
  romberg,
  simpson,
  trapezoid,
  type QuadState,
} from 'omai-engine/numerics/quadrature'
import { lgamma } from 'omai-engine/numerics/special'
import { foldIn, key, scrambledSobol, type Key } from 'omai-engine/random'
import { item, tensor, toFlat, type Value } from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'
import { slot } from '@lab/kit/plot/data'
import { annotations, cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  Player,
  Readouts,
  ResponsiveChart,
  Select,
  Toggle,
  useJob,
  useParams,
  usePlayback,
  useTokens,
  type ReadoutItem,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from 'react'

// ---------------------------------------------------------------------------------------------------------------------
// Integrands on [0, 1] with their exact integrals.

type Integrand = { value: string; label: string; f: (x: number) => number; exact: number }
type Line = { name: string; x: number[]; y: number[] }

const INTEGRANDS: Integrand[] = [
  { value: 'exp', label: 'eˣ (smooth)', f: Math.exp, exact: Math.E - 1 },
  {
    value: 'runge',
    label: '1/(1 + 25(2x − 1)²) (Runge)',
    f: (x) => 1 / (1 + 25 * (2 * x - 1) ** 2),
    exact: ((2 / 5) * Math.atan(5)) / 2,
  },
  { value: 'sqrt', label: '√x (singular derivative at 0)', f: Math.sqrt, exact: 2 / 3 },
  { value: 'kink', label: '|x − 0.3| (kink)', f: (x) => Math.abs(x - 0.3), exact: (0.3 ** 2 + 0.7 ** 2) / 2 },
  { value: 'oscillating', label: 'cos(40x)', f: (x) => Math.cos(40 * x), exact: Math.sin(40) / 40 },
]
const findIntegrand = (value: string) => INTEGRANDS.find((i) => i.value === value) ?? INTEGRANDS[0]!

/** A scalar function applied to every point of a value, the vectorised integrand the engine's rules take. */
const vectorised =
  (f: (x: number) => number) =>
  (x: Value): Value =>
    tensor(toFlat(x).map(f))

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
// 1. Error against the number of evaluations.

const INTEGRAND_OPTIONS = INTEGRANDS.map(({ value, label }) => ({ value, label }))

export function ErrorVsNSpecimen() {
  const t = useTokens()
  const { values: v, set } = useParams({ which: 'exp' as string })
  const g = findIntegrand(v.which)
  const curves = useMemo<Line[]>(() => {
    const err = (value: number) => Math.max(Math.abs(value - g.exact), 1e-17)
    const f = vectorised(g.f)
    const panels = [2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048]
    const counts = Array.from({ length: 40 }, (_, i) => i + 1)
    // The trapezoid and Simpson rules integrate samples: f on n + 1 equally spaced points.
    const samples = (n: number) => Array.from({ length: n + 1 }, (_, i) => g.f(i / n))
    // Romberg's table: row k has the trapezoid rule on 2^k panels (2^k + 1 evaluations) and its extrapolations.
    const rom = romberg(f, 0, 1, { tol: 0, rtol: 0, divmax: 11 })
    // Adaptive Gauss–Kronrod (QUADPACK qag) with no tolerance: every step bisects the worst interval.
    const gk = Array.from(
      iterate(quadAlgorithm(f, 0, 1, { epsabs: 0, epsrel: 0, limit: 60 }), { maxSteps: 60 }),
      (s) => s.state,
    )
    return [
      {
        name: 'trapezoid',
        x: panels.map((n) => n + 1),
        y: panels.map((n) => err(item(trapezoid(samples(n), { dx: 1 / n })))),
      },
      {
        name: 'Simpson',
        x: panels.map((n) => n + 1),
        y: panels.map((n) => err(item(simpson(samples(n), { dx: 1 / n })))),
      },
      { name: 'Gauss–Legendre', x: counts, y: counts.map((n) => err(item(fixedQuad(f, 0, 1, n)))) },
      {
        name: 'Romberg',
        x: rom.table.map((_, k) => 2 ** k + 1),
        y: rom.table.map((row, k) => err(row[k] ?? Number.NaN)),
      },
      { name: 'adaptive Gauss–Kronrod', x: gk.map((s) => s.evaluations), y: gk.map((s) => err(s.estimate)) },
    ]
  }, [g])
  const build = useCallback(
    (fig: Figure) =>
      cartesian([lines(curves.map((l, i) => ({ ...l, colour: slot(t, i), markers: true })))], {
        figure: fig,
        x: { label: 'evaluations of f', scale: 'log', limits: [1, 3000] },
        y: { label: 'absolute error', scale: 'log', limits: [1e-17, 1] },
      }),
    [curves, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Quadrature error against evaluations"
      purpose="On a smooth integrand the trapezoid error falls as n⁻², Simpson's as n⁻⁴ and Gauss–Legendre's faster than any power; a kink or singular derivative caps every fixed rule at a low order, and only adaptive subdivision recovers."
      controls={
        <Select
          label="integrand on [0, 1]"
          value={v.which}
          options={INTEGRAND_OPTIONS}
          onChange={(which) => set({ which })}
        />
      }
      caption="|estimate − exact| against evaluations of f, log-log, on axes held across integrands so the slopes compare. Errors below 10⁻¹⁷ (machine precision) are drawn at 10⁻¹⁷. Switch to |x − 0.3| or √x: every fixed rule flattens to a low order, while adaptive Gauss–Kronrod keeps falling."
    >
      <ResponsiveChart aspect={720 / 340} narrowAspect={1.1} build={build} />
    </FigureFrame>
  )
}

// ---------------------------------------------------------------------------------------------------------------------
// 2. Adaptive Gauss–Kronrod subdivision.

const ADAPTIVE_X = Array.from({ length: 400 }, (_, i) => i / 399)

/** The integrand with the current intervals' boundaries, the interval bisected last shaded. */
function Subdivision({ g, s }: { g: Integrand; s: QuadState }) {
  const t = useTokens()
  const ys = useMemo(() => ADAPTIVE_X.map(g.f), [g])
  const range = useMemo((): [number, number] => {
    const top = Math.max(...ys)
    const bottom = Math.min(0, ...ys)
    const pad = 0.05 * (top - bottom)
    return [bottom - pad, top + pad]
  }, [ys])
  // The boundaries as one broken line: a vertical bar at each interval's left end and at 1.
  const bars = useMemo(() => {
    const ends = [...s.intervals.map((i) => i.a), 1]
    return {
      x: ends.flatMap((a) => [a, a, Number.NaN]),
      y: ends.flatMap(() => [range[0], range[1], Number.NaN]),
    }
  }, [s.intervals, range])
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          ...(s.split ? [annotations({ regions: [{ x: [s.split[0], s.split[1]], colour: t.muted }] })] : []),
          lines([{ name: 'boundaries', x: bars.x, y: bars.y, colour: t.muted, width: 1 }]),
          lines([{ name: 'f', x: ADAPTIVE_X, y: ys, colour: slot(t, 0) }]),
        ],
        { figure: fig, legend: false, x: { label: 'x', limits: [0, 1] }, y: { label: 'f(x)', limits: range } },
      ),
    [bars, ys, range, s.split, t],
  )
  return <ResponsiveChart aspect={720 / 240} narrowAspect={1.5} build={build} />
}

export function AdaptiveSpecimen() {
  const { values: v, set } = useParams({ which: 'sqrt' as string, logTol: -10 })
  const g = findIntegrand(v.which)
  const logTol = v.logTol
  const states = useMemo(
    () =>
      Array.from(
        iterate(quadAlgorithm(vectorised(g.f), 0, 1, { epsabs: 10 ** logTol, epsrel: 0, limit: 200 }), {
          maxSteps: 200,
        }),
        (s) => s.state,
      ),
    [g, logTol],
  )
  const series = useMemo(
    () => ({
      'estimated error': states.map((s) => s.error),
      'actual error': states.map((s) => Math.max(Math.abs(s.estimate - g.exact), 1e-17)),
      intervals: states.map((s) => s.intervals.length),
    }),
    [states, g],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      exportFormats={[]}
      title="Adaptive Gauss–Kronrod subdivision"
      purpose="Adaptive quadrature bisects the interval with the largest error estimate, so the intervals crowd where the integrand is hard and the estimated error bounds the actual one."
      controls={
        <>
          <Select label="integrand" value={v.which} options={INTEGRAND_OPTIONS} onChange={(which) => set({ which })} />
          <NumberField
            label="log₁₀ tolerance"
            value={logTol}
            onChange={(l) => set({ logTol: l })}
            min={-14}
            max={-3}
            step={1}
            integer
          />
        </>
      }
      caption="Play from step 0: each step bisects one interval (shaded). The vertical bars are the interval boundaries; they crowd at the √x singularity (or the kink, or the Runge peak). The estimated error comes from the 7-point Gauss rule nested inside the 15-point Kronrod rule; on the log scale it stays above the actual error."
    >
      <TraceView
        id="quadrature-adaptive"
        series={series}
        show={['estimated error', 'actual error']}
        picture={(position) => {
          const s = states[position]
          return s ? <Subdivision g={g} s={s} /> : null
        }}
        extra={(position) => [{ label: 'evaluations', value: String(states[position]?.evaluations ?? 0) }]}
      />
    </FigureFrame>
  )
}

// ---------------------------------------------------------------------------------------------------------------------
// 3. Monte Carlo against quasi–Monte Carlo.

/** Errors and standard errors of a list of quadrature results. */
const errorsOf = (rs: { value: number; standardError: number }[]) => ({
  error: rs.map((r) => Math.max(Math.abs(r.value - 1), 1e-17)),
  se: rs.map((r) => r.standardError),
})

/** ∏ (π/2) sin(π x_j) at each row of points [n, d]; its integral over [0, 1]^d is 1. */
const sineProduct =
  (d: number) =>
  (p: Value): Value => {
    const v = toFlat(p)
    const n = v.length / d
    return tensor(
      Array.from({ length: n }, (_, i) => {
        let prod = 1
        for (let j = 0; j < d; j++) prod *= (Math.PI / 2) * Math.sin(Math.PI * (v[i * d + j] ?? 0))
        return prod
      }),
    )
  }

/**
 * Randomised quasi–Monte Carlo on scrambled Sobol points: the mean over independently scrambled replicates, with the
 * standard error from their spread (the engine's quasiMonteCarlo uses shifted Halton points only).
 */
function scrambledSobolEstimate(f: (p: Value) => Value, d: number, k: Key, n: number, replicates: number) {
  const means = Array.from({ length: replicates }, (_, r) => {
    const values = toFlat(f(scrambledSobol(foldIn(k, r), n, d)))
    return values.reduce((a, b) => a + b, 0) / n
  })
  const m = means.reduce((a, b) => a + b, 0) / replicates
  const variance = means.reduce((a, b) => a + (b - m) ** 2, 0) / (replicates - 1)
  return { value: m, standardError: Math.sqrt(variance / replicates) }
}

type McResults = {
  ns: number[]
  mc: { error: number[]; se: number[] }
  sobol: { error: number[]; se: number[] }
  halton: { error: number[]; se: number[] }
  lastSe: number
}
const MC_NS = [64, 128, 256, 512, 1024, 2048, 4096, 8192]

export function MonteCarloSpecimen() {
  const t = useTokens()
  const { values: v, set } = useParams({ d: 4, seed: 1 })
  const { d, seed } = v
  // A few hundred thousand integrand evaluations: run in slices that yield to the page between sample sizes.
  const job = useJob<McResults>({
    inputs: [d, seed],
    stages: [
      {
        name: 'integrating',
        run: function* () {
          const f = sineProduct(d)
          const box = Array.from({ length: d }, (): [number, number] => [0, 1])
          const root = key(seed)
          const mc: { value: number; standardError: number }[] = []
          const sobol: { value: number; standardError: number }[] = []
          const halton: { value: number; standardError: number }[] = []
          for (const [i, n] of MC_NS.entries()) {
            const r = monteCarlo(f, box, foldIn(foldIn(root, 0), n), 8 * n)
            mc.push({ value: item(r.value), standardError: r.standardError })
            yield (i + 0.33) / MC_NS.length
            sobol.push(scrambledSobolEstimate(f, d, foldIn(foldIn(root, 1), n), n, 8))
            yield (i + 0.67) / MC_NS.length
            const h = quasiMonteCarlo(f, box, foldIn(foldIn(root, 2), n), n, 8)
            halton.push({ value: item(h.value), standardError: h.standardError })
            yield (i + 1) / MC_NS.length
          }
          return {
            ns: MC_NS.map((n) => 8 * n),
            mc: errorsOf(mc),
            sobol: errorsOf(sobol),
            halton: errorsOf(halton),
            lastSe: mc.at(-1)?.standardError ?? Number.NaN,
          }
        },
      },
    ],
  })
  // Keep the last finished result on screen (faded) while a new one is computed.
  const last = useRef<McResults | undefined>(undefined)
  if (job.phase === 'done' && job.result) last.current = job.result
  const results = last.current
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        results
          ? [
              lines([
                { name: 'Monte Carlo |error|', x: results.ns, y: results.mc.error, colour: slot(t, 0), markers: true },
                {
                  name: 'Monte Carlo standard error',
                  x: results.ns,
                  y: results.mc.se,
                  colour: slot(t, 0),
                  dash: 'dashed',
                },
                {
                  name: 'Sobol (scrambled) |error|',
                  x: results.ns,
                  y: results.sobol.error,
                  colour: slot(t, 1),
                  markers: true,
                },
                {
                  name: 'Sobol standard error',
                  x: results.ns,
                  y: results.sobol.se,
                  colour: slot(t, 1),
                  dash: 'dashed',
                },
                {
                  name: 'Halton (shifted) |error|',
                  x: results.ns,
                  y: results.halton.error,
                  colour: slot(t, 2),
                  markers: true,
                },
              ]),
            ]
          : [],
        {
          figure: fig,
          x: { label: 'evaluations n', scale: 'log', limits: [400, 80000] },
          y: { label: 'error', scale: 'log' },
        },
      ),
    [results, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Monte Carlo against quasi–Monte Carlo"
      purpose="Monte Carlo's error falls as n^(−1/2) in every dimension; randomised low-discrepancy points fall nearly as n⁻¹ in low dimension and lose their edge as d grows."
      controls={
        <>
          <NumberField
            label="dimension d"
            value={d}
            onChange={(x) => set({ d: x })}
            min={1}
            max={12}
            step={1}
            integer
          />
          <NumberField label="seed" value={seed} onChange={(x) => set({ seed: x })} min={1} max={30} step={1} integer />
        </>
      }
      readouts={[
        {
          label: 'largest n: MC standard error',
          value: results ? results.lastSe.toExponential(2) : job.phase === 'running' ? 'computing…' : '',
        },
      ]}
      caption="∫ ∏(π/2)sin(πx_j) dx = 1 over [0, 1]^d. Solid: |error|; dashed: the standard error (Monte Carlo from its n samples, Sobol from 8 independently scrambled replicates; Halton uses 8 random shifts). Raise d from 1 to 12 and the Sobol line's slope approaches Monte Carlo's."
    >
      <div style={{ opacity: job.phase === 'running' ? 0.5 : 1, transition: 'opacity 150ms' }}>
        <ResponsiveChart aspect={720 / 320} narrowAspect={1.2} build={build} />
      </div>
    </FigureFrame>
  )
}

// ---------------------------------------------------------------------------------------------------------------------
// 4. Gaussian nodes and weights.

type Family = 'legendre' | 'hermite' | 'laguerre'
const RULES: { value: Family; label: string }[] = [
  { value: 'legendre', label: 'Gauss–Legendre, weight 1 on [−1, 1]' },
  { value: 'hermite', label: 'Gauss–Hermite, weight e^{−x²}' },
  { value: 'laguerre', label: 'Gauss–Laguerre, weight e^{−x} on [0, ∞)' },
]

export function GaussNodesSpecimen() {
  const t = useTokens()
  const { values: v, set } = useParams({ family: 'legendre' as Family, n: 8 })
  const { family, n } = v
  const { nodes, weights, check, stems } = useMemo(() => {
    const rule = family === 'legendre' ? gaussLegendre(n) : family === 'hermite' ? gaussHermite(n) : gaussLaguerre(n)
    const x = toFlat(rule.nodes)
    const w = toFlat(rule.weights)
    // ∫ w(x) x^{2n−2} dx against the exact moment, a check that the rule integrates high degrees exactly:
    // 2/(k + 1) on [−1, 1]; Γ((k + 1)/2) for Hermite (even k); k! = Γ(k + 1) for Laguerre.
    const k = 2 * n - 2
    const estimate = w.reduce((s, wi, i) => s + wi * (x[i] ?? 0) ** k, 0)
    const exact =
      family === 'legendre' ? 2 / (k + 1) : Math.exp(item(lgamma(family === 'hermite' ? (k + 1) / 2 : k + 1)))
    // Stems from the axis (or, on a log axis, from below the smallest weight) to each weight, as one broken line.
    const base = family === 'legendre' ? 0 : Math.min(...w.filter((u) => u > 0)) / 10
    return {
      nodes: x,
      weights: w,
      check: Math.abs(estimate - exact) / exact,
      stems: {
        x: x.flatMap((xi) => [xi, xi, Number.NaN]),
        y: w.flatMap((wi) => [base, wi, Number.NaN]),
      },
    }
  }, [family, n])
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'stems', x: stems.x, y: stems.y, colour: slot(t, 0), width: 1.5 }]),
          points([{ name: 'weights', x: nodes, y: weights, colour: slot(t, 0) }]),
        ],
        {
          figure: fig,
          legend: false,
          x: { label: 'node xᵢ' },
          y: { label: 'weight wᵢ', scale: family === 'legendre' ? 'linear' : 'log' },
        },
      ),
    [stems, nodes, weights, family, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Gaussian quadrature nodes and weights"
      purpose="An n-point Gaussian rule puts its nodes at the roots of the n-th orthogonal polynomial for its weight, and so integrates every polynomial of degree up to 2n − 1 exactly."
      controls={
        <>
          <Select label="rule" value={family} options={RULES} onChange={(f) => set({ family: f })} />
          <NumberField label="points n" value={n} onChange={(m) => set({ n: m })} min={1} max={40} step={1} integer />
        </>
      }
      readouts={[{ label: `relative error of the degree-${2 * n - 2} moment`, value: check.toExponential(2) }]}
      caption="Each stem is one node and its weight. Weights shrink towards the ends; for Hermite and Laguerre (log scale) they fall by many orders of magnitude far out. The readout checks the highest even moment the rule should integrate exactly."
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.3} build={build} />
    </FigureFrame>
  )
}

/** Integrals over infinite ranges: a check that quad handles infinite limits. */
export function InfiniteLimitsSpecimen() {
  const cases = useMemo(
    () =>
      [
        {
          label: '∫ e^{−x²} over ℝ = √π',
          f: (x: number) => Math.exp(-x * x),
          a: -Infinity,
          b: Infinity,
          exact: Math.sqrt(Math.PI),
        },
        { label: '∫₀^∞ 1/(1 + x²) = π/2', f: (x: number) => 1 / (1 + x * x), a: 0, b: Infinity, exact: Math.PI / 2 },
        { label: '∫₀^∞ x³e^{−x} = 6', f: (x: number) => x ** 3 * Math.exp(-x), a: 0, b: Infinity, exact: 6 },
        { label: '∫_{−∞}^0 eˣ = 1', f: Math.exp, a: -Infinity, b: 0, exact: 1 },
      ].map((c) => {
        const r = quad(vectorised(c.f), c.a, c.b, { epsabs: 1e-12, epsrel: 1e-12 })
        return { ...c, value: item(r.value), error: r.error, evaluations: r.evaluations }
      }),
    [],
  )
  const romb = useMemo(() => {
    // Romberg's error estimate: the change between the last two diagonal entries of its table.
    const r = romberg(vectorised(Math.exp), 0, 1)
    const rows = r.table.length
    const diag = (k: number) => r.table[k]?.[k] ?? Number.NaN
    return { value: r.value, error: Math.abs(diag(rows - 1) - diag(rows - 2)), evaluations: 2 ** (rows - 1) + 1 }
  }, [])
  return (
    <FigureFrame
      width="fill"
      height="auto"
      exportFormats={[]}
      title="Infinite limits and error estimates"
      purpose="quad maps an infinite interval onto a finite one by a change of variables (QUADPACK's QAGI) and integrates there adaptively; its error estimate bounds the actual error."
    >
      <table className="w-full text-xs">
        <thead className="text-muted-foreground">
          <tr>
            <th className="text-left font-normal">integral</th>
            <th className="text-right font-normal">estimate</th>
            <th className="text-right font-normal">estimated error</th>
            <th className="text-right font-normal">actual error</th>
            <th className="text-right font-normal">evaluations</th>
          </tr>
        </thead>
        <tbody className="font-mono tabular-nums">
          {cases.map((c) => (
            <tr key={c.label}>
              <td className="font-sans">{c.label}</td>
              <td className="text-right">{c.value.toPrecision(15)}</td>
              <td className="text-right">{c.error.toExponential(1)}</td>
              <td className="text-right">{Math.abs(c.value - c.exact).toExponential(1)}</td>
              <td className="text-right">{c.evaluations}</td>
            </tr>
          ))}
          <tr>
            <td className="font-sans">Romberg ∫₀¹ eˣ = e − 1</td>
            <td className="text-right">{romb.value.toPrecision(15)}</td>
            <td className="text-right">{romb.error.toExponential(1)}</td>
            <td className="text-right">{Math.abs(romb.value - (Math.E - 1)).toExponential(1)}</td>
            <td className="text-right">{romb.evaluations}</td>
          </tr>
        </tbody>
      </table>
    </FigureFrame>
  )
}
