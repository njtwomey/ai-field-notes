import { useCallback, useMemo } from 'react'
import { grad } from 'omai-engine/autodiff'
import { gamma, laplace, normal } from 'omai-engine/dists'
import { exp, item, linspace, mul, sin, square, sum, tensor, toFlat, type Value } from 'omai-engine/tensor'
import { cartesian, lines, subplots } from 'omai-render/charts'
import { type Figure, gridSpec } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { grid, slot } from './plot/data'

/** f(x) = sin(ωx)·e^(−x²/8), written once with omai-engine tensor ops so grad gives f′. */
const wave =
  (omega: number) =>
  (x: Value): Value =>
    mul(sin(mul(omega, x)), exp(mul(-1 / 8, square(x))))

const X_RANGE: [number, number] = [-4, 4]
const CIRCLE = grid(0, 2 * Math.PI, 97)

/**
 * Two rows sharing x: f above (equal aspect, twice the height), f′ = grad(f) below, one draggable x₀ for both. A handle
 * on each panel needs one chart per panel (an overlay projects a chart's first grid), so the rows are two charts with
 * the same x limits in one hover group.
 */
export function SharedXFigure() {
  const t = useTokens()
  const { values: v, set } = useParams({ omega: 1.5, x0: 1 })
  const { top, bottom, y0, slope } = useMemo(() => {
    const f = wave(v.omega)
    const x = linspace(X_RANGE[0], X_RANGE[1], 321)
    const xs = toFlat(x)
    const df = grad((u: Value) => sum(f(u)))
    return {
      top: { x: xs, y: toFlat(f(x)) },
      bottom: { x: xs, y: toFlat(df(x)) },
      y0: item(f(tensor(v.x0))),
      slope: item(grad(f)(tensor(v.x0))),
    }
  }, [v.omega, v.x0])
  // A live tangent and a unit circle at x₀: with equal units the circle is round.
  const tangent = useMemo(
    () => ({
      line: { x: [v.x0 - 1, v.x0 + 1], y: [y0 - slope, y0 + slope] },
      circle: { x: CIRCLE.map((a) => v.x0 + Math.cos(a)), y: CIRCLE.map((a) => y0 + Math.sin(a)) },
    }),
    [v.x0, y0, slope],
  )
  const buildTop = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'f(x)', ...top, colour: t.tab0 },
            { name: 'tangent', ...tangent.line, colour: t.tab2, dash: 'dashed' },
            { name: 'unit circle at x₀', ...tangent.circle, colour: t.tab3, width: 1 },
          ]),
        ],
        {
          figure: fig,
          tooltip: 'axis',
          aspect: 'equal',
          x: { limits: X_RANGE, show: false },
          y: { label: 'f' },
        },
      ),
    [top, tangent, t],
  )
  const buildBottom = useCallback(
    (fig: Figure) =>
      cartesian([lines([{ name: 'f′(x)', ...bottom, colour: t.tab1 }])], {
        figure: fig,
        tooltip: 'axis',
        x: { label: 'x', limits: X_RANGE },
        y: { label: 'f′' },
      }),
    [bottom, t],
  )
  const handle = (
    <DraggableLine
      axis="x"
      value={v.x0}
      onChange={(x0) => set({ x0 })}
      min={X_RANGE[0]}
      max={X_RANGE[1]}
      step={0.01}
      label="x₀"
    />
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Subplots: two rows sharing x"
      purpose="f above at twice the height, f′ = grad(f) below. The plot areas share left and right edges."
      controls={
        <>
          <NumberField label="ω" value={v.omega} onChange={(omega) => set({ omega })} min={0.5} max={4} />
          <NumberField label="x₀" value={v.x0} onChange={(x0) => set({ x0 })} min={-4} max={4} />
        </>
      }
      readouts={[
        { label: 'f(x₀)', value: formatNumber(y0) },
        { label: 'f′(x₀)', value: formatNumber(slope) },
      ]}
      caption="Hover either panel and both show the pointer (the two charts share a group). The top panel has equal units on x and f (aspect equal): one unit is as long on y as on x, so the unit circle is round. Both panels hold x to [−4, 4]. Drag x₀ in either panel."
    >
      <div className="flex flex-col gap-1">
        <ResponsiveChart aspect={720 / 280} narrowAspect={1.6} build={buildTop} group="kit-shared-x" overlay={handle} />
        <ResponsiveChart
          aspect={720 / 150}
          narrowAspect={3}
          build={buildBottom}
          group="kit-shared-x"
          overlay={handle}
        />
      </div>
    </FigureFrame>
  )
}

/** The densities of the shared-y figure, from omai-engine's distributions. */
const DENSITIES = (() => {
  const x = grid(-4, 4, 201)
  const tt = grid(0.01, 6, 300)
  const p = (d: { prob: (x: number[]) => Value }, at: number[]) => toFlat(d.prob(at))
  return {
    left: [
      { name: 'normal', x, y: p(normal(0, 1), x), k: 0 },
      { name: 'Laplace', x, y: p(laplace(0, Math.SQRT1_2), x), k: 1 },
    ],
    right: [
      { name: 'gamma(2, 1)', x: tt, y: p(gamma(2, 1), tt), k: 2 },
      { name: 'exponential(1)', x: tt, y: p(gamma(1, 1), tt), k: 3 },
    ],
  }
})()

const SHARED_Y = gridSpec(1, 2, {
  widthRatios: [3, 2],
  cells: [
    { id: 'line', row: 0, col: 0 },
    { id: 'half', row: 0, col: 1, sharey: 'line' },
  ],
})

/** Two columns sharing y: densities on the real line and on the positive half-line, on one density scale. */
export function SharedYFigure() {
  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      subplots(
        SHARED_Y,
        {
          line: {
            layers: [lines(DENSITIES.left.map(({ k, ...c }) => ({ ...c, colour: slot(t, k) })))],
            options: { x: { label: 'x' }, y: { label: 'density' } },
          },
          half: {
            layers: [lines(DENSITIES.right.map(({ k, ...c }) => ({ ...c, colour: slot(t, k) })))],
            options: { x: { label: 't' } },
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
      title="Subplots: two columns sharing y"
      purpose="Densities on the real line (left) and on the positive half-line (right), on one density scale."
      caption="The right cell shares the left cell's y (gridSpec sharey): one range from both panels' data, tick labels on the left panel only, and the plot areas share top and bottom edges. Widths are 3 : 2. The densities come from omai-engine's distributions."
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}

const CELLS = (() => {
  const a = grid(0, 2 * Math.PI, 200)
  const b = grid(0.1, 10, 200)
  return {
    r0c0: { name: 'sin', x: a, y: a.map(Math.sin), k: 0 },
    r0c1: { name: 'log', x: b, y: b.map((v) => Math.log(v) / 2.5), k: 1 },
    r1c0: { name: 'sin²', x: a, y: a.map((v) => 3 * Math.sin(v) ** 2), k: 2 },
    r1c1: { name: '1000/x', x: b, y: b.map((v) => 1000 / (v * v + 400)), k: 3 },
  }
})()

const GRID = gridSpec(2, 2, {
  cells: [
    { id: 'r0c0', row: 0, col: 0 },
    { id: 'r0c1', row: 0, col: 1, sharey: 'r0c0' },
    { id: 'r1c0', row: 1, col: 0, sharex: 'r0c0' },
    { id: 'r1c1', row: 1, col: 1, sharex: 'r0c1', sharey: 'r1c0' },
  ],
})

/** A 2 × 2 grid: columns share x, rows share y. */
export function GridFigure() {
  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      subplots(
        GRID,
        Object.fromEntries(
          Object.entries(CELLS).map(([id, { k, ...c }]) => [
            id,
            {
              layers: [lines([{ ...c, colour: slot(t, k) }])],
              options: {
                x: { label: id.endsWith('c0') ? 'θ' : 'x (0.1 – 10)' },
                y: { label: 'value' },
                title: c.name,
              },
            },
          ]),
        ),
        { figure: fig, tooltip: 'axis', legend: false },
      ),
    [t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Subplots: a 2 × 2 grid"
      purpose="Columns share an x axis, rows a y axis; hover is linked within the grid."
      caption="Every column has its own x range and every row its own y range. Tick labels appear only on the bottom row and the left column. The bottom-right panel's y labels differ in width from the bottom-left's, but plot edges still line up."
    >
      <ResponsiveChart aspect={720 / 420} narrowAspect={1} build={build} />
    </FigureFrame>
  )
}
