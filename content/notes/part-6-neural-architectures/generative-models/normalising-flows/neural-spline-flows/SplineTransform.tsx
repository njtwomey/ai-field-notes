import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  inBox,
  onGraph,
  ResponsiveChart,
  useParams,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { type DerivativeRule, type Knot, knotDerivatives, splineAt, splineCurves } from './spline'

const BOUND = 3
const VIEW: [number, number] = [-4, 4]
const GAP = 0.08
type Preset = 'bimodal' | 'identity' | 'skewed'
const PRESETS: Record<Preset, Knot[]> = {
  bimodal: [
    [-1.6, -0.9],
    [-0.4, -0.6],
    [0.4, 0.6],
    [1.6, 0.9],
  ],
  identity: [
    [-1.8, -1.8],
    [-0.6, -0.6],
    [0.6, 0.6],
    [1.8, 1.8],
  ],
  skewed: [
    [-2.2, -2.6],
    [-1.2, -2.3],
    [0.2, -1.9],
    [1.4, 0.4],
  ],
}
const PRESET_OPTIONS: { value: Preset; label: string }[] = [
  { value: 'bimodal', label: 'two modes' },
  { value: 'skewed', label: 'skewed' },
  { value: 'identity', label: 'identity' },
]
const RULES: { value: DerivativeRule; label: string }[] = [
  { value: 'harmonic', label: 'harmonic mean of neighbouring slopes' },
  { value: 'unit', label: 'all equal to 1' },
]

/** A monotone rational-quadratic spline with draggable knots, its log-derivative and what it does to a Gaussian. */
export function SplineTransform() {
  const { values, set } = useParams({
    preset: 'bimodal' as Preset,
    knots: PRESETS.bimodal,
    rule: 'harmonic' as DerivativeRule,
    query: 0.7,
  })
  const t = useTokens()
  const knots = useMemo<Knot[]>(() => [[-BOUND, -BOUND], ...values.knots, [BOUND, BOUND]], [values.knots])
  const derivatives = useMemo(() => knotDerivatives(knots, values.rule), [knots, values.rule])
  const curves = useMemo(() => splineCurves(knots, derivatives, VIEW[0], VIEW[1], 401), [knots, derivatives])
  const at = useMemo(() => splineAt(knots, derivatives, values.query), [knots, derivatives, values.query])
  const g = useCallback((x: number) => splineAt(knots, derivatives, x).y, [knots, derivatives])

  const buildMap = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'identity', x: VIEW, y: VIEW, colour: t.muted, dash: 'dashed', width: 1 },
            { name: '$g(x)$', x: curves.xs, y: curves.ys, colour: t.tab0, width: 2.5 },
            {
              name: 'query',
              x: [values.query, values.query],
              y: [VIEW[0], at.y],
              colour: t.muted,
              dash: 'dotted',
              width: 1,
            },
          ]),
          points([
            {
              name: 'fixed end knots',
              x: [-BOUND, BOUND],
              y: [-BOUND, BOUND],
              colour: t.fg,
              symbol: 'rect',
              size: 7,
            },
            {
              name: 'knot labels',
              x: values.knots.map((k) => k[0]),
              y: values.knots.map((k) => k[1]),
              symbol: 'none',
              labels: values.knots.map((_, i) => `knot ${i + 1}`),
              labelOffset: [8, 10],
              labelColour: t.fg,
            },
          ]),
        ],
        {
          figure: fig,
          title: 'The spline $y = g(x)$',
          aspect: 'equal',
          legend: false,
          x: { label: '$x$', limits: VIEW },
          y: { label: '$y = g(x)$', limits: VIEW },
        },
      ),
    [curves, values.knots, values.query, at, t],
  )
  const buildLogDerivative = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'zero', x: VIEW, y: [0, 0], colour: t.muted, dash: 'dashed', width: 1 },
            { name: "$\\log g'(x)$", x: curves.xs, y: curves.logDerivative, colour: t.tab2, width: 2 },
          ]),
          points([
            { name: 'query', x: [values.query], y: [at.logDerivative], colour: t.fg, symbol: 'diamond', size: 10 },
          ]),
        ],
        {
          figure: fig,
          title: "$\\log g'(x)$, the log-determinant",
          legend: false,
          x: { label: '$x$', limits: VIEW },
          y: { label: "$\\log g'(x)$" },
        },
      ),
    [curves, values.query, at, t],
  )
  const buildDensity = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: '$\\mathcal{N}(0, 1)$',
              x: curves.xs,
              y: curves.xs.map((x) => Math.exp(-0.5 * x * x) / Math.sqrt(2 * Math.PI)),
              colour: t.muted,
              dash: 'dashed',
              width: 1,
            },
            { name: 'density of $g(z)$', x: curves.xs, y: curves.density, colour: t.tab1, width: 2 },
          ]),
        ],
        {
          figure: fig,
          title: 'Density of $y = g(z)$, $z \\sim \\mathcal{N}(0, 1)$',
          legend: false,
          x: { label: '$y$', limits: VIEW },
          y: { label: 'density', limits: [0, Math.max(0.5, ...curves.density) * 1.05] },
        },
      ),
    [curves, t],
  )

  // Handles: the four interior knots, each kept between its neighbours so the spline stays increasing, and the query
  // point, kept on the curve.
  const handles: [number, number][] = [
    ...values.knots.map((k) => [k[0], k[1]] as [number, number]),
    [values.query, at.y],
  ]
  const between = (i: number) => {
    const lo = knots[i] ?? [-BOUND, -BOUND]
    const hi = knots[i + 2] ?? [BOUND, BOUND]
    return inBox([lo[0] + GAP, hi[0] - GAP], [lo[1] + GAP, hi[1] - GAP])
  }

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A monotone rational-quadratic spline"
      controls={
        <>
          <Select
            label="start from"
            value={values.preset}
            options={PRESET_OPTIONS}
            onChange={(v) => set({ preset: v, knots: PRESETS[v] })}
          />
          <Select
            label="interior knot derivatives"
            value={values.rule}
            options={RULES}
            onChange={(v) => set({ rule: v })}
          />
        </>
      }
      readouts={[
        { label: '$x$', value: formatNumber(values.query) },
        { label: '$y = g(x)$', value: formatNumber(at.y) },
        { label: "$\\log g'(x)$", value: formatNumber(at.logDerivative) },
        { label: '$g^{-1}(g(x))$', value: formatNumber(at.back) },
      ]}
      caption="Five bins on $[-3, 3]$: the two end knots are fixed at the corners and the spline is the identity outside them. Drag the four interior knots; each stays between its neighbours, so every bin rises and the spline is increasing. The derivative at each interior knot is either the harmonic mean of the two neighbouring bin slopes, which follows the knots smoothly, or 1. Drag the amber point along the curve to read $g(x)$, its log-derivative (the layer's log-determinant, green in the middle panel) and the exact inverse, computed by solving one quadratic. Right: a single spline turns a standard normal into the density of $y = g(z)$ (orange), which is high where the spline is flat and can have several modes, which no affine map can produce."
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
        <ResponsiveChart
          className="min-w-0"
          square
          build={buildMap}
          overlay={
            <DraggablePoints
              points={handles}
              labels={['knot 1', 'knot 2', 'knot 3', 'knot 4', 'query point on the curve']}
              colour={(i) => (i === 4 ? t.tab3 : t.tab0)}
              constrainEach={(i) => (i === 4 ? onGraph(g, VIEW) : between(i))}
              onChange={(pts) => {
                const q = pts[4]
                const moved = pts.slice(0, 4).map((p) => [Number(p[0].toFixed(2)), Number(p[1].toFixed(2))] as Knot)
                set({ knots: moved, ...(q ? { query: Number(q[0].toFixed(2)) } : {}) })
              }}
            />
          }
        />
        <ResponsiveChart className="min-w-0" aspect={1} build={buildLogDerivative} />
        <ResponsiveChart className="min-w-0" aspect={1} build={buildDensity} />
      </div>
    </FigureFrame>
  )
}
