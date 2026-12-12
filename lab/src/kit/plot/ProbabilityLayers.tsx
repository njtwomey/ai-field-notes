/** UI-kit figures for the probability and field layers: histogram, density, pmf, support, heatmap, contours. */
import { useCallback, useMemo, useState } from 'react'
import { rosenbrock } from 'omai-engine/datasets'
import { beta, binomial, type Distribution, gamma, normal, poisson, type Support, uniform } from 'omai-engine/dists'
import { gradientDescentAlgorithm } from 'omai-engine/optim'
import { keyFromPath } from 'omai-engine/random'
import { log1p, tensor, toFlat } from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'
import {
  annotations,
  cartesian,
  contours,
  density,
  heatmap,
  histogram,
  lines,
  pmf,
  points,
  vectorField,
} from 'omai-render/charts'
import { extentOf, type Figure, niceRange } from 'omai-render/figure'
import {
  Choice,
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  ResponsiveChart,
  Select,
  Toggle,
  useParams,
  useTokens,
  useHeldRange,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { ascentPath, BUMPS, bump, density2, gradient, grid, type Vec2 } from './data'

const draws = (d: Distribution, seed: string, n: number) => toFlat(d.sample(keyFromPath(0, seed), [n]))

// ── Histogram ────────────────────────────────────────────────────────────────────────────────────────────────────────

type Draws = '200' | '2000' | '20000'

/** Gamma draws binned by omai-engine's histogram (Freedman–Diaconis), under the density they are drawn from. */
export function HistogramFigure() {
  const t = useTokens()
  const { values: v, set } = useParams({ shape: 2, n: '2000' as Draws, counts: false as boolean })
  const dist = useMemo(() => gamma(v.shape, 1), [v.shape])
  const values = useMemo(() => draws(dist, 'histogram-kit', Number(v.n)), [dist, v.n])
  // The x axis is support-bound: it starts at 0, the Gamma's lower end; its upper end fits the data and only grows.
  const xRange = useHeldRange([0, niceRange([0, extentOf(values)?.[1] ?? 1])[1]], String(v.counts))
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          histogram(values, { bins: 'fd', density: !v.counts, name: 'draws', colour: t.tab0, opacity: 0.45 }),
          ...(v.counts
            ? []
            : [
                density(dist, {
                  range: [1e-3, xRange[1]],
                  n: 300,
                  name: `Gamma(${formatNumber(v.shape)}, 1)`,
                  colour: t.fg,
                }),
              ]),
        ],
        { figure: fig, x: { label: 'x', limits: xRange }, y: { label: v.counts ? 'count' : 'density' } },
      ),
    [values, dist, v.counts, v.shape, xRange, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Histogram: draws under their density"
      purpose="Gamma(k, 1) draws (seeded) binned by omai-engine's stats histogram (Freedman–Diaconis), with the density they come from."
      controls={
        <>
          <NumberField label="shape k" value={v.shape} onChange={(shape) => set({ shape })} min={0.5} max={8} />
          <Choice label="draws" value={v.n} onChange={(n) => set({ n })} options={['200', '2000', '20000'] as const} />
          <Toggle label="counts" value={v.counts} onChange={(counts) => set({ counts })} />
        </>
      }
      caption="The x axis is support-bound: it starts at 0, the Gamma's lower end, and its unbounded end fits the data (it only grows, and starts again when counts switches)."
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.3} build={build} />
    </FigureFrame>
  )
}

// ── Density ──────────────────────────────────────────────────────────────────────────────────────────────────────────

// Inside the unit interval: below a = 1 the density is infinite at 0, so the curves stop short of the ends.
const UNIT = grid(0.005, 0.995, 397)

/** Three Beta densities on the support-bound unit interval, with a held density axis. */
export function DensityFigure() {
  const t = useTokens()
  const { values: v, set } = useParams({ a: 2, b: 5 })
  const curves = useMemo(
    () =>
      [
        { name: 'Beta(a, b)', d: beta(v.a, v.b), colour: t.tab0, fill: true },
        { name: 'Beta(b, a)', d: beta(v.b, v.a), colour: t.tab1, fill: false },
        { name: 'Beta(a, a)', d: beta(v.a, v.a), colour: t.tab2, fill: false, dash: 'dashed' as const },
      ].map(({ d, ...c }) => ({ ...c, y: toFlat(d.prob(UNIT)) })),
    [v.a, v.b, t],
  )
  const yRange = useHeldRange(niceRange([0, extentOf(curves.flatMap((c) => c.y))?.[1] ?? 1]))
  const build = useCallback(
    (fig: Figure) =>
      cartesian([lines(curves.map(({ fill, ...c }) => ({ ...c, x: UNIT, ...(fill ? { area: 0.12 } : {}) })))], {
        figure: fig,
        x: { label: 'x', limits: [0, 1] },
        y: { label: 'density', limits: yRange },
      }),
    [curves, yRange],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Density: Beta densities on the unit interval"
      purpose="Beta(a, b), its mirror Beta(b, a) and the symmetric Beta(a, a), each evaluated by its omai-engine distribution."
      controls={
        <>
          <NumberField label="a" value={v.a} onChange={(a) => set({ a })} min={0.3} max={8} />
          <NumberField label="b" value={v.b} onChange={(b) => set({ b })} min={0.3} max={8} />
        </>
      }
      caption="The x axis is the support [0, 1] exactly. The density axis only grows: it rises when a density peaks higher and never jumps back. Below a = 1 the density is infinite at 0; the curve stops short of the end rather than spiking the axis."
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.3} build={build} />
    </FigureFrame>
  )
}

// ── Mass ─────────────────────────────────────────────────────────────────────────────────────────────────────────────

/** Poisson and binomial mass functions with equal means. */
export function MassFigure() {
  const t = useTokens()
  const { values: v, set } = useParams({ mean: 4, n: 20 })
  const yRange = useHeldRange(
    niceRange([
      0,
      Math.max(
        ...toFlat(poisson(v.mean).prob(grid(0, 25, 26))),
        ...toFlat(binomial(v.n, v.mean / v.n).prob(grid(0, 25, 26))),
      ),
    ]),
  )
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          pmf(poisson(v.mean), { range: [0, 25], name: 'Poisson(λ)', colour: t.tab0 }),
          pmf(binomial(v.n, v.mean / v.n), { range: [0, 25], name: 'Binomial(n, λ/n)', colour: t.tab1 }),
        ],
        { figure: fig, x: { label: 'k', limits: [-0.5, 25.5] }, y: { label: 'P(K = k)', limits: yRange } },
      ),
    [v.mean, v.n, yRange, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Mass: a Poisson and a binomial with one mean"
      purpose="Poisson(λ) and Binomial(n, λ/n) as stems at each integer; the binomial tends to the Poisson as n grows."
      controls={
        <>
          <NumberField label="λ" value={v.mean} onChange={(mean) => set({ mean })} min={0.5} max={12} />
          <NumberField label="n" value={v.n} onChange={(n) => set({ n })} integer min={12} max={60} />
        </>
      }
      caption="Each mass function is a pmf layer: a stem and a dot per integer. The probability axis only grows."
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.3} build={build} />
    </FigureFrame>
  )
}

// ── Support ──────────────────────────────────────────────────────────────────────────────────────────────────────────

type SupportName = 'Normal(0, 1)' | 'Gamma(2, 1)' | 'Beta(2, 3)' | 'Uniform(−1, 2)'
const SUPPORTS: Record<SupportName, () => Distribution> = {
  'Normal(0, 1)': () => normal(0, 1),
  'Gamma(2, 1)': () => gamma(2, 1),
  'Beta(2, 3)': () => beta(2, 3),
  'Uniform(−1, 2)': () => uniform(-1, 2),
}
const SUPPORT_NAMES = Object.keys(SUPPORTS) as SupportName[]
const VIEW: [number, number] = [-2.5, 6]

/** The ends of a support on the real line: where each lies (±∞ when unbounded) and whether it is in the support. */
function ends(s: Support): { lo: number; hi: number; loClosed: boolean; hiClosed: boolean } {
  const at = (v: unknown) => toFlat(tensor(v as number))[0] ?? Number.NaN
  switch (s.kind) {
    case 'positive':
      return { lo: 0, hi: Number.POSITIVE_INFINITY, loClosed: false, hiClosed: false }
    case 'nonNegative':
      return { lo: 0, hi: Number.POSITIVE_INFINITY, loClosed: true, hiClosed: false }
    case 'unitInterval':
      return { lo: 0, hi: 1, loClosed: true, hiClosed: true }
    case 'interval':
      return { lo: at(s.low), hi: at(s.high), loClosed: true, hiClosed: true }
    case 'greaterThan':
      return { lo: at(s.low), hi: Number.POSITIVE_INFINITY, loClosed: false, hiClosed: false }
    case 'lessThan':
      return { lo: Number.NEGATIVE_INFINITY, hi: at(s.high), loClosed: false, hiClosed: false }
    default:
      return { lo: Number.NEGATIVE_INFINITY, hi: Number.POSITIVE_INFINITY, loClosed: false, hiClosed: false }
  }
}

/** Where each distribution lives: a band along the axis, open or closed ends, the outside shaded. */
export function SupportBandFigure() {
  const t = useTokens()
  const [name, setName] = useState<SupportName>('Gamma(2, 1)')
  const dist = useMemo(() => SUPPORTS[name](), [name])
  const e = useMemo(() => ends(dist.support), [dist])
  const curve = useMemo(() => {
    const x = grid(Math.max(VIEW[0], e.lo), Math.min(VIEW[1], e.hi), 401)
    return { x, y: toFlat(dist.prob(x)) }
  }, [dist, e])
  const yRange = useHeldRange(niceRange([0, extentOf(curve.y)?.[1] ?? 1]), name)
  const build = useCallback(
    (fig: Figure) => {
      const lo = Math.max(VIEW[0], e.lo)
      const hi = Math.min(VIEW[1], e.hi)
      const finite = [
        { x: e.lo, closed: e.loClosed },
        { x: e.hi, closed: e.hiClosed },
      ].filter((p) => Number.isFinite(p.x))
      return cartesian(
        [
          annotations({
            regions: [
              ...(e.lo > VIEW[0] ? [{ x: [VIEW[0], e.lo] as const, colour: t.grid }] : []),
              ...(e.hi < VIEW[1] ? [{ x: [e.hi, VIEW[1]] as const, colour: t.grid }] : []),
            ],
          }),
          lines([
            { name, ...curve, colour: t.fg },
            { name: 'support', x: [lo, hi], y: [0, 0], colour: t.tab0, width: 6 },
          ]),
          // A filled dot at a closed end, a hollow one at an open end; none where the support is unbounded.
          ...finite.map((p) =>
            points([
              {
                x: [p.x],
                y: [0],
                colour: t.tab0,
                symbol: p.closed ? 'circle' : 'emptyCircle',
                size: 11,
                outline: p.closed,
              },
            ]),
          ),
        ],
        { figure: fig, legend: false, x: { label: 'x', limits: VIEW }, y: { label: 'density', limits: yRange } },
      )
    },
    [curve, e, name, yRange, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Support: where a distribution lives"
      purpose="The support as a band along the bottom edge: a filled dot at a closed end, a hollow dot at an open one, off the plot where it is unbounded; the outside is shaded."
      controls={
        <Select
          label="distribution"
          value={name}
          onChange={setName}
          options={SUPPORT_NAMES.map((value) => ({ value, label: value }))}
        />
      }
      caption="The ends come from the distribution's support in omai-engine (positive, unit interval, interval or real). The density axis only grows while one distribution is shown and starts again when the distribution changes."
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.3} build={build} />
    </FigureFrame>
  )
}

// ── Heatmap and contours ─────────────────────────────────────────────────────────────────────────────────────────────

const HX = grid(-3.5, 3.5, 71)
const LEVELS = [0.2, 0.4, 0.6, 0.8]
type Scale = 'sequential' | 'diverging' | 'categorical'
const FIELDS = (() => {
  const dens = HX.map((yv) => HX.map((xv) => density2(xv, yv)))
  const flat = dens.flat()
  const mean = flat.reduce((a, b) => a + b, 0) / flat.length
  const diverging = dens.map((row) => row.map((v) => v - mean))
  return {
    sequential: dens,
    diverging,
    bound: Math.max(...diverging.flat().map(Math.abs)),
    categorical: HX.map((yv) =>
      HX.map((xv) => {
        const v = BUMPS.map((b) => bump(b, xv, yv))
        const top = Math.max(...v)
        return top < 0.05 ? Number.NaN : v.indexOf(top)
      }),
    ),
  }
})()

/** A field as a heatmap: sequential, diverging (symmetric, pale midpoint) or categorical; a draggable start. */
export function RasterFigure() {
  const t = useTokens()
  const [scale, setScale] = useState<Scale>('sequential')
  const [showContours, setShowContours] = useState(true)
  const [start, setStart] = useState<Vec2>([2.2, 2.4])
  const [rate, setRate] = useState(0.6)
  // The heatmap layer is memoised apart from the moving overlays.
  const surface = useMemo(
    () =>
      scale === 'sequential'
        ? heatmap(FIELDS.sequential, { x: HX, y: HX, ramp: 'blues', label: 'density' })
        : scale === 'diverging'
          ? heatmap(FIELDS.diverging, {
              x: HX,
              y: HX,
              ramp: 'rdbu',
              centre: 0,
              range: [-FIELDS.bound, FIELDS.bound],
              label: 'density − mean',
            })
          : heatmap(FIELDS.categorical, {
              x: HX,
              y: HX,
              smooth: 'cells',
              ramp: [t.tab0, t.tab1, t.tab2],
              range: [0, 2],
              colourBar: false,
            }),
    [scale, t],
  )
  const levels = useMemo(
    () => contours(FIELDS.sequential, { x: HX, y: HX, levels: LEVELS, colour: t.fg, width: 1 }),
    [t],
  )
  const path = useMemo(() => ascentPath(start, rate, 40), [start, rate])
  const g = useMemo(() => gradient(...start), [start])
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          surface,
          ...(showContours ? [levels] : []),
          lines([
            {
              name: 'gradient ascent',
              ...path,
              colour: scale === 'sequential' ? t.tab1 : t.tab4,
              markers: true,
              width: 2,
            },
          ]),
          vectorField([{ from: start, to: [start[0] + g[0], start[1] + g[1]], magnitude: 1 }], {
            colour: t.fg,
            head: 8,
            width: 2,
          }),
        ],
        {
          figure: fig,
          aspect: 'equal',
          adjustable: 'box',
          x: { label: 'x', limits: [-3.5, 3.5] },
          y: { label: 'y', limits: [-3.5, 3.5] },
        },
      ),
    [surface, levels, showContours, path, scale, start, g, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Heatmap: a field with contours and a draggable start"
      purpose="A mixture of three bumps on a 71 × 71 grid with a gradient-ascent path from a draggable start."
      controls={
        <>
          <Choice
            label="scale"
            value={scale}
            onChange={setScale}
            options={['sequential', 'diverging', 'categorical'] as const}
          />
          <NumberField label="step size" value={rate} onChange={setRate} min={0.05} max={2} />
          <Toggle label="contours" value={showContours} onChange={setShowContours} />
        </>
      }
      readouts={[{ label: 'density at start', value: formatNumber(density2(...start)) }]}
      caption="Drag the start: the path (omai-engine's gradient descent on the negative density) and the gradient arrow follow, and the memoised heatmap layer is reused. Diverging is symmetric about zero: zero is the pale midpoint, the extremes are saturated. In the categorical scale the bumps take the first three palette slots and faint cells are blank. Equal units, the plot box fitted to the grid."
    >
      <ResponsiveChart
        aspect={720 / 420}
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

const ROSENBROCK = rosenbrock(2)
const RA = grid(-2, 2, 121)
const RB = grid(-1, 3, 121)
/** log(1 + Rosenbrock) on the grid, rows along b: omai-engine's test function on a batch of points. */
const LANDSCAPE = RB.map((b) => toFlat(log1p(ROSENBROCK.f(tensor(RA.map((a) => [a, b]))))))
/** 400 fixed-rate gradient-descent steps (learning rate 0.0015) from (−1.5, 2.5): the start and every 8th iterate. */
const ITERATES = (() => {
  const x: number[] = []
  const y: number[] = []
  const run = gradientDescentAlgorithm(ROSENBROCK.f, [-1.5, 2.5], {
    step: 'fixed',
    learningRate: 0.0015,
    gradTol: 0,
    maxIterations: 400,
  })
  for (const { t, state } of iterate(run, { seed: 0, maxSteps: 400 }))
    if (t === 0 || (t - 1) % 8 === 0) {
      x.push(state.x[0] ?? Number.NaN)
      y.push(state.x[1] ?? Number.NaN)
    }
  return { x, y }
})()

/** Contours of the Rosenbrock function with gradient-descent iterates. */
export function ContoursFigure() {
  const t = useTokens()
  const { values: v, set } = useParams({ levels: 8 })
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          contours(LANDSCAPE, { x: RA, y: RB, levels: grid(0.5, 7, v.levels), colour: t.muted, labels: false }),
          lines([{ name: 'gradient descent', ...ITERATES, colour: t.tab1, markers: true }]),
          points([{ name: 'minimum', x: [1], y: [1], colour: t.fg, size: 10 }]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: 'a', limits: [-2, 2] },
          y: { label: 'b', limits: [-1, 3] },
        },
      ),
    [v.levels, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Contours: a loss landscape and an optimiser"
      purpose="Level sets of log(1 + Rosenbrock), (1 − a)² + 100(b − a²)², by marching squares, with gradient-descent iterates."
      controls={
        <NumberField label="levels" value={v.levels} onChange={(levels) => set({ levels })} integer min={3} max={16} />
      }
      caption="The landscape is omai-engine's rosenbrock test function; the iterates are its fixed-rate gradient descent (every 8th of 400 steps)."
    >
      <ResponsiveChart aspect={720 / 360} narrowAspect={1} build={build} />
    </FigureFrame>
  )
}
