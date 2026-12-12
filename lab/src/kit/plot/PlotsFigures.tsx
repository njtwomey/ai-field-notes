/** UI-kit figures for multi-panel charts: shared axes, equal units, a categorical x and a heatmap aligned with curves. */
import { useCallback, useMemo, useState } from 'react'
import { grad } from 'omai-engine/autodiff'
import { normal } from 'omai-engine/dists'
import { keyFromPath } from 'omai-engine/random'
import { exp, item, mul, sin, square, sum, tensor, toFlat, type Value } from 'omai-engine/tensor'
import { cartesian, density, heatmap, histogram, lines, points, subplots } from 'omai-render/charts'
import { extentOf, type Figure, gridSpec, niceRange, padRange } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  useHeldRange,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { density2, grid } from './data'

const X_RANGE: [number, number] = [-4, 4]
const XS = grid(-4, 4, 321)
const CIRCLE = grid(0, 2 * Math.PI, 97)
const wave =
  (w: number) =>
  (x: Value): Value =>
    mul(sin(mul(w, x)), exp(mul(-1 / 8, square(x))))

/**
 * f above with equal units (a round unit circle), f′ below; one x range and one x₀ handle on both panels. Each panel is
 * its own chart (a handle projects a chart's first grid), with the same x limits and one hover group.
 */
export function SharedAxisFigure() {
  const t = useTokens()
  const { values: v, set } = useParams({ omega: 1.5, x0: 1 })
  const { f, df, f0 } = useMemo(() => {
    const fn = wave(v.omega)
    const x = tensor(XS)
    return {
      f: toFlat(fn(x)),
      df: toFlat(grad((u: Value) => sum(fn(u)))(x)),
      f0: item(fn(tensor(v.x0))),
    }
  }, [v.omega, v.x0])
  // f′ grows with ω: its axis only grows, so it does not jump back while ω moves.
  const dfRange = useHeldRange(niceRange(padRange(extentOf(df) ?? [-1, 1], 0.04)))
  const buildTop = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'f(x)', x: XS, y: f, colour: t.tab0 },
            {
              name: 'unit circle at x₀',
              x: CIRCLE.map((a) => v.x0 + Math.cos(a)),
              y: CIRCLE.map((a) => f0 + Math.sin(a)),
              colour: t.tab3,
              width: 1,
            },
          ]),
        ],
        { figure: fig, tooltip: 'axis', aspect: 'equal', x: { limits: X_RANGE, show: false }, y: { label: 'f' } },
      ),
    [f, f0, v.x0, t],
  )
  const buildBottom = useCallback(
    (fig: Figure) =>
      cartesian([lines([{ name: 'f′(x)', x: XS, y: df, colour: t.tab1 }])], {
        figure: fig,
        tooltip: 'axis',
        x: { label: 'x', limits: X_RANGE },
        y: { label: 'f′', limits: dfRange },
      }),
    [df, dfRange, t],
  )
  const handle = (
    <DraggableLine axis="x" value={v.x0} onChange={(x0) => set({ x0 })} min={-4} max={4} step={0.01} label="x₀" />
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Panels sharing one x axis"
      purpose="Both charts take the same x range, x labels on the lower panel only. The upper panel's y has equal units with x."
      controls={
        <>
          <NumberField label="ω" value={v.omega} onChange={(omega) => set({ omega })} min={0.5} max={4} />
          <NumberField label="x₀" value={v.x0} onChange={(x0) => set({ x0 })} min={-4} max={4} />
        </>
      }
      readouts={[{ label: 'f(x₀)', value: formatNumber(f0) }]}
      caption="The upper panel has equal units (the unit circle at x₀ is round); the lower panel's f′ axis only grows as ω changes. f′ comes from omai-engine's grad. Hover either panel and both show the pointer. Drag x₀ on either panel."
    >
      <div className="flex flex-col gap-1">
        <ResponsiveChart
          aspect={720 / 280}
          narrowAspect={1.6}
          build={buildTop}
          group="kit-shared-axis"
          overlay={handle}
        />
        <ResponsiveChart
          aspect={720 / 150}
          narrowAspect={3}
          build={buildBottom}
          group="kit-shared-axis"
          overlay={handle}
        />
      </div>
    </FigureFrame>
  )
}

const INPUT = normal(0, 1)
const SAMPLES = toFlat(INPUT.sample(keyFromPath(0, 'cov-kit'), [4000]))
const MAP_X = grid(-3.5, 3.5, 281)
const COV_GRID = gridSpec(2, 2, {
  heightRatios: [3, 2],
  widthRatios: [3, 1.2],
  cells: [
    { id: 'map', row: 0, col: 0 },
    { id: 'output', row: 0, col: 1, sharey: 'map' },
    { id: 'input', row: 1, col: 0, sharex: 'map' },
  ],
})

/** A change of variables: the map, the output density rotated beside it, the input density below it. */
export function ChangeOfVariablesFigure() {
  const t = useTokens()
  const { values: v, set } = useParams({ scale: 1.5 })
  const { gx, outputs } = useMemo(() => {
    const g = (x: number) => Math.tanh(v.scale * x)
    return { gx: MAP_X.map(g), outputs: SAMPLES.map(g) }
  }, [v.scale])
  const build = useCallback(
    (fig: Figure) =>
      subplots(
        COV_GRID,
        {
          map: {
            layers: [lines([{ name: 'g(x)', x: MAP_X, y: gx, colour: t.fg, width: 2 }])],
            options: { y: { label: 'y = tanh(s·x)', limits: [-1.05, 1.05] } },
          },
          output: {
            layers: [
              histogram(outputs, { bins: 40, density: true, horizontal: true, name: 'y draws', colour: t.tab1 }),
            ],
            options: { x: { label: 'p(y)' } },
          },
          input: {
            layers: [
              histogram(SAMPLES, { bins: 40, density: true, name: 'x draws', colour: t.tab0 }),
              density(INPUT, { range: [-3.5, 3.5], name: 'N(0, 1)', colour: t.fg }),
            ],
            options: { x: { label: 'x' }, y: { label: 'p(x)' } },
          },
        },
        { figure: fig },
      ),
    [gx, outputs, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Subplots: a map with its input and output densities"
      purpose="y = tanh(s·x) for x ~ N(0, 1): the map (top left), a histogram of y laid along y beside it (top right, sharing y), and the input below (sharing x)."
      controls={<NumberField label="s" value={v.scale} onChange={(scale) => set({ scale })} min={0.3} max={4} />}
      caption="The top-right cell shares the map's y and the bottom-left cell shares its x (gridSpec sharey and sharex), so the panels line up edge to edge; the bottom-right cell is empty. The rotated histogram is horizontal. The 4000 draws come from omai-engine's normal distribution, seeded."
    >
      <ResponsiveChart aspect={720 / 440} narrowAspect={1} build={build} />
    </FigureFrame>
  )
}

const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
const COUNTS = [31, 28, 35, 40, 52, 61, 70, 66, 50, 42, 33, 30]
const RATE = COUNTS.map((c, i) => c / (20 + 3 * i))
const MONTH_INDEX = MONTHS.map((_, i) => i)
const MONTH_GRID = gridSpec(2, 1, {
  heightRatios: [2, 1],
  cells: [
    { id: 'count', row: 0, col: 0 },
    { id: 'rate', row: 1, col: 0, sharex: 'count' },
  ],
})
const monthAxis = { label: 'month', limits: [-0.5, 11.5] as [number, number], format: (v: number) => MONTHS[v] ?? '' }

/** Months on a shared x axis in two panels: counts per month as bars above a rate per month. */
export function CategoricalFigure() {
  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      subplots(
        MONTH_GRID,
        {
          count: {
            // Bars at integer positions (a histogram with one bin per month, weighted by its count).
            layers: [
              histogram(MONTH_INDEX, {
                bins: MONTH_INDEX.flatMap((k) => [k - 0.4, k + 0.4]),
                weights: COUNTS,
                name: 'count',
                colour: t.tab0,
                opacity: 1,
              }),
            ],
            options: { x: monthAxis, y: { label: 'count' } },
          },
          rate: {
            layers: [lines([{ name: 'rate', x: MONTH_INDEX, y: RATE, colour: t.tab1, markers: true }])],
            options: { x: monthAxis, y: { label: 'rate' } },
          },
        },
        { figure: fig, tooltip: 'axis' },
      ),
    [t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Subplots: months on a shared x axis"
      purpose="Months at integer positions, labelled by name; a bar chart above a line through the same months."
      caption="Hover either panel: both share x, so the pointer and the tooltip show the month in both. The axis labels the integer positions with the month names (its format)."
    >
      <ResponsiveChart aspect={720 / 320} narrowAspect={1.3} build={build} />
    </FigureFrame>
  )
}

const HX = grid(-3.5, 3.5, 71)
const DENSITY = HX.map((yv) => HX.map((xv) => density2(xv, yv)))
const ALIGNED = gridSpec(2, 1, {
  heightRatios: [3, 2],
  cells: [
    { id: 'heatmap', row: 0, col: 0 },
    { id: 'slice', row: 1, col: 0, sharex: 'heatmap' },
  ],
})

/** A heatmap with its colour bar above a slice curve: the grid keeps the bar's room in both rows, so the edges align. */
export function RasterAlignedFigure() {
  const t = useTokens()
  const [level, setLevel] = useState(0.5)
  const slice = useMemo(() => HX.map((xv) => density2(xv, level)), [level])
  const sliceRange = useHeldRange(niceRange(padRange(extentOf(slice) ?? [0, 1], 0.04)))
  const surface = useMemo(() => heatmap(DENSITY, { x: HX, y: HX, ramp: 'blues', label: 'density' }), [])
  const build = useCallback(
    (fig: Figure) =>
      subplots(
        ALIGNED,
        {
          heatmap: {
            layers: [surface],
            options: { x: { limits: [-3.5, 3.5] }, y: { label: 'y', limits: [-3.5, 3.5] } },
          },
          slice: {
            layers: [lines([{ name: 'density at y₀', x: HX, y: slice, colour: t.tab1 }])],
            options: { x: { label: 'x' }, y: { label: 'density at y₀', limits: sliceRange } },
          },
        },
        { figure: fig },
      ),
    [surface, slice, sliceRange, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Subplots: a heatmap aligned with a curve"
      purpose="The bump density as a heatmap (with its colour bar) above its slice at y = y₀. The colour bar's room is kept down the whole column."
      readouts={[{ label: 'y₀', value: formatNumber(level) }]}
      caption="Drag y₀ on the heatmap (a horizontal handle). The heatmap's plot area and the curve's start and end at the same pixels, though only the heatmap has a colour bar; the slice's axis only grows."
    >
      <ResponsiveChart
        aspect={720 / 440}
        narrowAspect={1}
        build={build}
        overlay={
          <DraggableLine axis="y" value={level} onChange={setLevel} min={-3.5} max={3.5} step={0.01} label="y₀" />
        }
      />
    </FigureFrame>
  )
}

const BINS = grid(0.05, 0.95, 10)
const OBSERVED = BINS.map((b) => Math.min(1, Math.max(0, b + 0.12 * Math.sin(6 * b))))
const BIN_COUNTS = BINS.map((b) => Math.round(400 * Math.exp(-((b - 0.3) ** 2) / 0.08) + 20))
const SQUARE = gridSpec(2, 1, {
  heightRatios: [1, 0.25],
  hspace: 6,
  cells: [
    { id: 'calibration', row: 0, col: 0 },
    { id: 'counts', row: 1, col: 0, sharex: 'calibration' },
  ],
})

/** A calibration curve on the unit square, square, with a tight strip of bin counts under it. */
export function UnitSquareFigure() {
  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      subplots(
        SQUARE,
        {
          calibration: {
            layers: [
              lines([
                { name: 'perfect calibration', x: [0, 1], y: [0, 1], colour: t.muted, dash: 'dashed' },
                { name: 'observed', x: BINS, y: OBSERVED, colour: t.tab0 },
              ]),
              points([{ name: 'bins', x: BINS, y: OBSERVED, colour: t.tab0 }]),
            ],
            options: {
              aspect: 'equal',
              adjustable: 'box',
              x: { limits: [0, 1] },
              y: { label: 'observed frequency', limits: [0, 1] },
            },
          },
          counts: {
            layers: [
              histogram(BINS, {
                bins: BINS.flatMap((b) => [b - 0.04, b + 0.04]),
                weights: BIN_COUNTS,
                name: 'count',
                colour: t.muted,
                opacity: 1,
              }),
            ],
            options: { x: { label: 'predicted probability', limits: [0, 1] }, y: { label: 'count' } },
          },
        },
        { figure: fig, tooltip: 'axis' },
      ),
    [t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Subplots: a square unit square with a tight strip"
      purpose="A reliability diagram on [0, 1]² with equal units (square, diagonal at 45°) and its bin counts in a tight strip sharing x."
      caption="The upper cell keeps equal units by shrinking its box (adjustable box), so the diagonal runs at 45°; the strip is a quarter of its height, 6 px below it (gridSpec hspace)."
    >
      <div className="mx-auto w-full max-w-md">
        <ResponsiveChart aspect={0.85} build={build} />
      </div>
    </FigureFrame>
  )
}
