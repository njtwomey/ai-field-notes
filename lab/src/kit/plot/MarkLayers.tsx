/** UI-kit figures for the basic layers: lines, points, bars, bands, signed areas, segments, vectors, rugs, annotations, handles. */
import { useCallback, useMemo, useState } from 'react'
import { grad } from 'omai-engine/autodiff'
import { klDivergence, normal } from 'omai-engine/dists'
import { henonMap, orbit } from 'omai-engine/dynamics'
import { trapezoid } from 'omai-engine/numerics/quadrature'
import { ndtr } from 'omai-engine/numerics/special'
import { Generator, keyFromPath } from 'omai-engine/random'
import { exp, item, mul, sin, square, sub, sum, tensor, toArray, toFlat, type Value } from 'omai-engine/tensor'
import { annotations, band, bars, cartesian, density, lines, points, rug, vectorField } from 'omai-render/charts'
import { extentOf, type Figure, niceRange, padRange } from 'omai-render/figure'
import {
  Choice,
  DraggableLine,
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  ResponsiveChart,
  Toggle,
  useParams,
  useTokens,
  useHeldRange,
} from 'omai-render/react'
import { divergingRamp, formatNumber } from 'omai-render/theme'
import { grid, slot, type Vec2 } from './data'

const XS = grid(-4, 4, 401)
const wave =
  (w: number) =>
  (x: Value): Value =>
    mul(sin(mul(w, x)), exp(mul(-1 / 8, square(x))))

// ── Curve ────────────────────────────────────────────────────────────────────────────────────────────────────────────

/** A function, its derivative and a tangent at a draggable x₀; the y axis holds while ω changes. */
export function CurveFigure() {
  const t = useTokens()
  const { values: v, set } = useParams({ omega: 1.5, x0: 1 })
  const { f, df } = useMemo(() => {
    const fn = wave(v.omega)
    const x = tensor(XS)
    return { f: toFlat(fn(x)), df: toFlat(grad((u: Value) => sum(fn(u)))(x)) }
  }, [v.omega])
  const { f0, slope } = useMemo(() => {
    const fn = wave(v.omega)
    return { f0: item(fn(tensor(v.x0))), slope: item(grad(fn)(tensor(v.x0))) }
  }, [v.omega, v.x0])
  const yRange = useHeldRange(niceRange(padRange(extentOf([...f, ...df]) ?? [-1, 1], 0.04)))
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'f(x)', x: XS, y: f, colour: t.tab0 },
            { name: 'f′(x)', x: XS, y: df, colour: t.tab1, dash: 'dashed' },
            {
              name: 'tangent',
              x: [v.x0 - 1.2, v.x0 + 1.2],
              y: [f0 - 1.2 * slope, f0 + 1.2 * slope],
              colour: t.tab2,
            },
          ]),
        ],
        { figure: fig, x: { label: 'x', limits: [-4, 4] }, y: { label: 'value', limits: yRange } },
      ),
    [f, df, f0, slope, v.x0, yRange, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Lines: a tangent that follows a handle"
      purpose="f(x) = sin(ωx)·e^(−x²/8) and f′ (omai-engine's grad) as lines; the tangent at x₀ follows the handle."
      controls={
        <>
          <NumberField label="ω" value={v.omega} onChange={(omega) => set({ omega })} min={0.5} max={4} />
          <NumberField label="x₀" value={v.x0} onChange={(x0) => set({ x0 })} min={-4} max={4} />
        </>
      }
      readouts={[
        { label: 'f(x₀)', value: formatNumber(f0) },
        { label: 'f′(x₀)', value: formatNumber(slope) },
      ]}
      caption="Drag x₀ on the chart: the tangent moves with it. The y axis only grows: raising ω reshapes the curves on a fixed scale."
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

// ── Points ───────────────────────────────────────────────────────────────────────────────────────────────────────────

const CLASSES = ['setosa', 'versicolor', 'virginica']
const FOLD_SYMBOLS = ['circle', 'rect']

/** 60 seeded draws per class, about the origin; each class is shifted to its centroid. */
const OFFSETS = CLASSES.map((_, k) => {
  const g = new Generator(keyFromPath(0, 'points-kit', k))
  return { x: toFlat(g.normal([60], 0, 0.7)), y: toFlat(g.normal([60], 0, 0.7)) }
})

/** Three seeded classes with draggable centroids; colour is the class, shape is a second variable. */
export function PointsFigure() {
  const t = useTokens()
  const [centres, setCentres] = useState<Vec2[]>([
    [-2, -1],
    [2, -1],
    [0, 2],
  ])
  const [split, setSplit] = useState(true)
  const sets = useMemo(
    () =>
      CLASSES.flatMap((name, k) => {
        const [cx, cy] = centres[k] ?? [0, 0]
        const x = OFFSETS[k]?.x.map((v) => v + cx) ?? []
        const y = OFFSETS[k]?.y.map((v) => v + cy) ?? []
        if (!split) return [{ name, x, y, colour: slot(t, k) }]
        // Two folds per class: alternate draws, circles and squares, colour still the class.
        return [0, 1].map((fold) => ({
          name: `${name} ${fold === 0 ? '○' : '□'}`,
          x: x.filter((_, i) => i % 2 === fold),
          y: y.filter((_, i) => i % 2 === fold),
          colour: slot(t, k),
          symbol: FOLD_SYMBOLS[fold] ?? 'circle',
        }))
      }),
    [centres, split, t],
  )
  const build = useCallback(
    (fig: Figure) =>
      cartesian([points(sets)], {
        figure: fig,
        aspect: 'equal',
        x: { label: 'x₁', limits: [-5, 5] },
        y: { label: 'x₂', limits: [-4, 5] },
      }),
    [sets],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Points: classes, marker shapes and draggable centroids"
      purpose="Class k takes palette slot k; a second variable (the fold) can take its own marker shapes."
      controls={<Toggle label="shape by fold (○ □)" value={split} onChange={setSplit} />}
      caption="Drag a centroid (the ink marks): its class follows. Units are equal, so the clusters keep their shape. With the switch on, circles and squares mark two folds within each class; colour stays the class."
    >
      <ResponsiveChart
        aspect={720 / 360}
        narrowAspect={1}
        build={build}
        overlay={
          <DraggablePoints
            points={centres}
            onChange={(p) => setCentres(p.map((q): Vec2 => [q[0], q[1]]))}
            colour={t.fg}
            labels={CLASSES.map((c) => `centroid of ${c}`)}
          />
        }
      />
    </FigureFrame>
  )
}

/** The Hénon attractor: 30 000 points of omai-engine's orbit. */
export function DensePointsFigure() {
  const t = useTokens()
  const { values: v, set } = useParams({ a: 1.4 })
  const pts = useMemo(() => {
    const o = toArray(orbit(henonMap(v.a, 0.3), [0.1, 0.1], { n: 30000, transient: 100 })) as number[][]
    return { x: o.map((p) => p[0] ?? Number.NaN), y: o.map((p) => p[1] ?? Number.NaN) }
  }, [v.a])
  const build = useCallback(
    (fig: Figure) =>
      cartesian([points([{ name: 'orbit', ...pts, colour: t.tab0, size: 1.5, outline: false }])], {
        figure: fig,
        x: { label: 'x', limits: [-1.6, 1.6] },
        y: { label: 'y', limits: [-0.45, 0.45] },
      }),
    [pts, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Points: a dense attractor"
      purpose="The Hénon map xₙ₊₁ = 1 − a xₙ² + yₙ, yₙ₊₁ = 0.3 xₙ: 30 000 iterates as tiny unoutlined dots."
      controls={<NumberField label="a" value={v.a} onChange={(a) => set({ a })} min={1} max={1.42} step={0.01} />}
      caption="The orbit comes from omai-engine's henonMap and orbit (100 transient steps dropped). Small dots without outlines keep 30 000 marks readable. Lower a below about 1.06 and the orbit settles on a cycle."
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.3} build={build} />
    </FigureFrame>
  )
}

// ── Bars ─────────────────────────────────────────────────────────────────────────────────────────────────────────────

const FRUIT = ['apple', 'banana', 'cherry', 'damson', 'elder']
const FRUIT_COUNTS = [12, 7, 15, 4, 9]

/** Counts per category on a categorical x axis, and the same as horizontal bars on a categorical y axis. */
export function BarsFigure() {
  const t = useTokens()
  const buildVertical = useCallback(
    (fig: Figure) =>
      cartesian([bars(FRUIT, [{ name: 'count', values: FRUIT_COUNTS, colour: t.tab0 }])], {
        figure: fig,
        x: { label: 'fruit' },
        y: { label: 'count' },
      }),
    [t],
  )
  const buildHorizontal = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          // Alternate classes: two stacked groups, each zero where the other has the bar.
          bars(
            FRUIT,
            [0, 1].map((c) => ({
              name: `class ${c === 0 ? 'A' : 'B'}`,
              values: FRUIT_COUNTS.map((n, i) => (i % 2 === c ? n : 0)),
              colour: slot(t, c),
            })),
            { stacked: true, horizontal: true },
          ),
        ],
        { figure: fig, x: { label: 'count' }, y: { label: 'fruit' } },
      ),
    [t],
  )
  return (
    <>
      <FigureFrame
        width="fill"
        height="auto"
        title="Bars: a categorical x axis"
        purpose="bars(categories, groups) puts the categories on the x axis, labelled by name."
        caption="A bars layer sets its axis to categories; a category axis does not zoom."
      >
        <ResponsiveChart aspect={720 / 280} narrowAspect={1.3} build={buildVertical} />
      </FigureFrame>
      <FigureFrame
        width="fill"
        height="auto"
        title="Bars: horizontal, coloured by class"
        purpose="horizontal lays bars along y; each bar takes its class colour (alternate classes here)."
        caption="Each class is a group of bars, zero where the bar belongs to the other class, stacked so each category shows one bar."
      >
        <ResponsiveChart aspect={720 / 280} narrowAspect={1.3} build={buildHorizontal} />
      </FigureFrame>
    </>
  )
}

// ── Area ─────────────────────────────────────────────────────────────────────────────────────────────────────────────

const WALK_T = grid(0, 10, 101)
const WALK_SD = WALK_T.map((v) => Math.sqrt(v))
const WALK_MEAN = WALK_T.map((v) => 0.3 * v)

/** A band between two curves (mean ± k·sd of a random walk's position) and its mean. */
export function AreaFigure() {
  const t = useTokens()
  const { values: v, set } = useParams({ k: 1 })
  const upper = useMemo(() => WALK_MEAN.map((m, i) => m + v.k * (WALK_SD[i] ?? 0)), [v.k])
  const lower = useMemo(() => WALK_MEAN.map((m, i) => m - v.k * (WALK_SD[i] ?? 0)), [v.k])
  const yRange = useHeldRange(niceRange(padRange(extentOf([...upper, ...lower]) ?? [-1, 1], 0.04)))
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          band([{ name: `mean ± ${formatNumber(v.k)} sd`, x: WALK_T, lower, upper, colour: t.tab0, opacity: 0.3 }]),
          lines([{ name: 'mean', x: WALK_T, y: WALK_MEAN, colour: t.fg, width: 2 }]),
        ],
        { figure: fig, x: { label: 't' }, y: { label: 'position', limits: yRange } },
      ),
    [upper, lower, yRange, v.k, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Band: the region between two curves"
      purpose="The region between mean − k·sd and mean + k·sd of a drifting random walk."
      controls={<NumberField label="k" value={v.k} onChange={(k) => set({ k })} min={0.5} max={3} />}
      caption="A band takes a lower and an upper curve; the y axis only grows as k changes."
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.3} build={build} />
    </FigureFrame>
  )
}

// ── Signed area ──────────────────────────────────────────────────────────────────────────────────────────────────────

const KL_X = grid(-5, 5, 401)
const P = normal(0, 1)

/** KL(p‖q) as the net signed area under p log(p/q). */
export function SignedAreaFigure() {
  const t = useTokens()
  const { values: v, set } = useParams({ mu: 1, sd: 1.5 })
  const { integrand, net, exact } = useMemo(() => {
    const q = normal(v.mu, v.sd)
    const y = mul(P.prob(KL_X), sub(P.logProb(KL_X), q.logProb(KL_X)))
    return {
      integrand: toFlat(y),
      net: item(trapezoid(y, { x: KL_X })),
      exact: item(klDivergence(P, q)),
    }
  }, [v.mu, v.sd])
  const yRange = useHeldRange(niceRange(padRange(extentOf(integrand) ?? [-0.1, 0.1], 0.04)))
  const ramp = divergingRamp('rdbu')
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          // The two signs take the ends of the diverging ramp: red above zero, blue below.
          band([
            {
              name: 'p > q',
              x: KL_X,
              lower: KL_X.map(() => 0),
              upper: integrand.map((y) => Math.max(y, 0)),
              colour: ramp[ramp.length - 1] ?? t.tab1,
              opacity: 0.6,
            },
            {
              name: 'q > p',
              x: KL_X,
              lower: integrand.map((y) => Math.min(y, 0)),
              upper: KL_X.map(() => 0),
              colour: ramp[0] ?? t.tab0,
              opacity: 0.6,
            },
          ]),
          lines([{ name: 'p log(p/q)', x: KL_X, y: integrand, colour: t.fg, width: 1 }]),
          annotations({ labels: [{ at: [3.2, yRange[1] * 0.85], text: `KL = ${formatNumber(net)}` }] }),
        ],
        { figure: fig, x: { label: 'x' }, y: { label: 'p log(p/q)', limits: yRange } },
      ),
    [integrand, net, yRange, ramp, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Signed area: KL divergence as a net area"
      purpose="KL(p‖q) = ∫ p log(p/q) dx for p = N(0, 1) and q = N(μ, σ): positive where p > q, negative where q > p."
      controls={
        <>
          <NumberField label="μ (q)" value={v.mu} onChange={(mu) => set({ mu })} min={-2} max={2} />
          <NumberField label="σ (q)" value={v.sd} onChange={(sd) => set({ sd })} min={0.4} max={3} />
        </>
      }
      readouts={[
        { label: 'net area (trapezoid)', value: formatNumber(net) },
        { label: 'KL, closed form', value: formatNumber(exact) },
      ]}
      caption="The positive and negative parts take the two ends of the diverging ramp. The net area (omai-engine's trapezoid rule) matches the closed form (omai-engine's klDivergence)."
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.3} build={build} />
    </FigureFrame>
  )
}

// ── Segments ─────────────────────────────────────────────────────────────────────────────────────────────────────────

const SEG_X = grid(0, 10, 25)
const SEG_NOISE = toFlat(new Generator(keyFromPath(0, 'segments-kit')).normal([SEG_X.length]))
const SEG_Y = SEG_X.map((v, i) => 0.5 + 0.7 * v + (SEG_NOISE[i] ?? 0))
// The y axis keeps its first range (aifn `hold: 'initial'`): the data with the line at the opening slope.
const SEG_RANGE = niceRange(padRange(extentOf([...SEG_Y, 0.5, 0.5 + 0.8 * 10]) ?? [0, 10], 0.04))

/** Residuals from points to a line whose slope is a field. */
export function SegmentsFigure() {
  const t = useTokens()
  const { values: v, set } = useParams({ slope: 0.8 })
  const fit = useMemo(() => SEG_X.map((x) => 0.5 + v.slope * x), [v.slope])
  const sse = SEG_Y.reduce((a, y, i) => a + (y - (fit[i] ?? 0)) ** 2, 0)
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          // Segments as one broken line: from each point to the line, NaN between segments.
          lines([
            {
              name: 'residuals',
              x: SEG_X.flatMap((x) => [x, x, Number.NaN]),
              y: SEG_Y.flatMap((y, i) => [y, fit[i] ?? 0, Number.NaN]),
              colour: t.muted,
              width: 1,
            },
            { name: 'line', x: [0, 10], y: [fit[0] ?? 0, fit[fit.length - 1] ?? 0], colour: t.fg, width: 2 },
          ]),
          points([{ name: 'data', x: SEG_X, y: SEG_Y, colour: t.tab0 }]),
        ],
        { figure: fig, x: { label: 'x' }, y: { label: 'y', limits: SEG_RANGE } },
      ),
    [fit, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Segments: residuals to a line"
      purpose="Thin muted segments from each point to the line y = 0.5 + b·x."
      controls={<NumberField label="b" value={v.slope} onChange={(slope) => set({ slope })} min={-1} max={2} />}
      readouts={[{ label: 'sum of squares', value: formatNumber(sse) }]}
      caption="The y axis keeps the range it opened with, so the line visibly tilts as b changes."
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.3} build={build} />
    </FigureFrame>
  )
}

// ── Vectors ──────────────────────────────────────────────────────────────────────────────────────────────────────────

/** A vector with a draggable tip and its image under a matrix. */
export function VectorsFigure() {
  const t = useTokens()
  const [tip, setTip] = useState<Vec2>([1.5, 1])
  const { values: v, set } = useParams({ angle: 60, scale: 1.6 })
  const r = (v.angle * Math.PI) / 180
  const image: Vec2 = [
    v.scale * (Math.cos(r) * tip[0] - Math.sin(r) * tip[1]),
    v.scale * (Math.sin(r) * tip[0] + Math.cos(r) * tip[1]),
  ]
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          vectorField([{ from: [0, 0], to: tip, magnitude: 1 }], { colour: t.fg, head: 10, width: 2 }),
          vectorField([{ from: [0, 0], to: image, magnitude: 1 }], { colour: t.tab1, head: 10, width: 2 }),
          points([
            {
              x: [tip[0], image[0]],
              y: [tip[1], image[1]],
              labels: ['v', 'Av'],
              symbol: 'none',
              labelOffset: [6, -10],
            },
          ]),
        ],
        { figure: fig, aspect: 'equal', x: { label: 'x₁', limits: [-3, 3] }, y: { label: 'x₂', limits: [-3, 3] } },
      ),
    [tip, image[0], image[1], t], // eslint-disable-line react-hooks/exhaustive-deps -- image is a function of these
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Vectors: a draggable tip and its image"
      purpose="v (ink) and Av for A = s·R(θ), a rotation and scaling, in slot 1; equal units, so angles are true."
      controls={
        <>
          <NumberField
            label="θ (degrees)"
            value={v.angle}
            onChange={(angle) => set({ angle })}
            min={0}
            max={180}
            step={1}
          />
          <NumberField label="s" value={v.scale} onChange={(scale) => set({ scale })} min={0.5} max={3} />
        </>
      }
      caption="Drag the tip of v. When Av runs off the plot it is cut at the edge (omai-render draws no chevron where it leaves)."
    >
      <div className="mx-auto w-full max-w-md">
        <ResponsiveChart
          square
          build={build}
          overlay={
            <DraggablePoints
              points={[tip]}
              onChange={(p) => {
                const q = p[0]
                if (q) setTip([q[0], q[1]])
              }}
              constrain={inBox([-3, 3], [-3, 3])}
              colour={t.fg}
              labels={['v']}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}

// ── Rug ──────────────────────────────────────────────────────────────────────────────────────────────────────────────

const STANDARD = normal(0, 1)

/** Draws under the density they come from. */
export function RugFigure() {
  const t = useTokens()
  const { values: v, set } = useParams({ n: 40 })
  const draws = useMemo(() => toFlat(new Generator(keyFromPath(0, 'rug-kit')).normal([v.n])), [v.n])
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          density(STANDARD, { range: [-4, 4], name: 'N(0, 1)', colour: t.fg, fill: 0.12 }),
          rug(draws, { colour: t.tab0, name: 'draws' }),
        ],
        { figure: fig, x: { label: 'x', limits: [-4, 4] }, y: { label: 'density' } },
      ),
    [draws, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Rug: draws along the axis"
      purpose="A tick per draw along the bottom edge, under the N(0, 1) density they are drawn from."
      controls={
        <NumberField label="draws" value={v.n} onChange={(n) => set({ n })} integer min={5} max={200} step={5} />
      }
      caption="The draws come from omai-engine's seeded Generator."
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.3} build={build} />
    </FigureFrame>
  )
}

// ── Annotations ──────────────────────────────────────────────────────────────────────────────────────────────────────

const ANN_T = grid(0, 8, 321)
const ANN_F = ANN_T.map((v) => v * Math.exp(-v))
const TOP = Math.exp(-1)

/** A labelled maximum, a vertical line at the mean and a horizontal line at half height. */
export function AnnotationFigure() {
  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'f(t)', x: ANN_T, y: ANN_F, colour: t.tab0 },
            { name: 'mean', x: [2, 2], y: [0, 0.42], colour: t.muted, dash: 'dashed' },
            { name: 'half max', x: [0, 8], y: [TOP / 2, TOP / 2], colour: t.muted, dash: 'dashed' },
          ]),
          points([{ name: 'max', x: [1], y: [TOP], colour: t.fg }]),
          annotations({
            labels: [
              { at: [1.1, TOP + 0.02], text: 'max at t = 1' },
              { at: [2.1, 0.4], text: 'mean' },
              { at: [6.5, TOP / 2 + 0.015], text: 'half max' },
            ],
          }),
        ],
        { figure: fig, legend: false, x: { label: 't' }, y: { label: 'f(t)', limits: [0, 0.42] } },
      ),
    [t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Annotations: points and lines with labels"
      purpose="f(t) = t·e^(−t): its maximum at t = 1 (a labelled point), its mean t = 2 and half its height."
      caption="The labels are an annotations layer; the reference lines are dashed muted lines."
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.3} build={build} />
    </FigureFrame>
  )
}

// ── Handles ──────────────────────────────────────────────────────────────────────────────────────────────────────────

const CDF_X = grid(-4, 4, 321)
const CDF = toFlat(ndtr(CDF_X))

/** A cdf with an x handle (the threshold) or a y handle (the probability), each a natural place on the chart. */
export function HandleFigure() {
  const t = useTokens()
  const [threshold, setThreshold] = useState(0.5)
  const [p, setP] = useState(0.9)
  const [kind, setKind] = useState<'x' | 'y'>('x')
  const phi = item(ndtr(threshold))
  const q = item(STANDARD.ppf(p))
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'Φ(x)', x: CDF_X, y: CDF, colour: t.tab0 }]),
          points([
            kind === 'x'
              ? { name: 'Φ(threshold)', x: [threshold], y: [phi], colour: t.fg }
              : { name: 'quantile', x: [q], y: [p], colour: t.fg },
          ]),
        ],
        { figure: fig, x: { label: 'x', limits: [-4, 4] }, y: { label: 'Φ(x)', limits: [0, 1] } },
      ),
    [kind, threshold, phi, q, p, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Handles: a threshold and a probability"
      purpose="The standard normal cdf Φ. An x handle sets a threshold and reads Φ there; a y handle sets a probability and reads its quantile."
      controls={
        <Choice
          label="handle"
          value={kind}
          onChange={setKind}
          options={[
            { value: 'x', label: 'threshold (x)' },
            { value: 'y', label: 'probability (y)' },
          ]}
        />
      }
      readouts={
        kind === 'x'
          ? [{ label: 'Φ(threshold)', value: formatNumber(phi) }]
          : [{ label: 'quantile', value: formatNumber(q) }]
      }
      caption="Drag the handle; the axes hold still while it moves. Φ is omai-engine's ndtr and the quantile its normal ppf."
    >
      <ResponsiveChart
        aspect={720 / 280}
        narrowAspect={1.3}
        build={build}
        overlay={
          kind === 'x' ? (
            <DraggableLine
              axis="x"
              value={threshold}
              onChange={setThreshold}
              min={-4}
              max={4}
              step={0.01}
              label="threshold"
            />
          ) : (
            <DraggableLine axis="y" value={p} onChange={setP} min={0.001} max={0.999} step={0.001} label="p" />
          )
        }
      />
    </FigureFrame>
  )
}
