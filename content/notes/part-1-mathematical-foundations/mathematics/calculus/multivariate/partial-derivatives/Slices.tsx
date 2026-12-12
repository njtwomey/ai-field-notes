import { useCallback, useMemo, useState } from 'react'
import { cartesian, heatmap, lines, points } from 'omai-render/charts'
import { extentOf, type Figure, niceRange, padRange, type Range, unionRange } from 'omai-render/figure'
import { Choice, DraggablePoints, FigureFrame, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { linspace, toFlat } from 'omai-engine/tensor'
import palette from '@design/palette.json'

type Vec = [number, number]
type Fn = {
  f: (x: number, y: number) => number
  fx: (x: number, y: number) => number
  fy: (x: number, y: number) => number
}

const WIDTH = 0.5
const hill = (dx: number, dy: number) => Math.exp(-(dx * dx + dy * dy) / (2 * WIDTH ** 2))

const FUNCTIONS: Record<'hills' | 'ridge', Fn> = {
  // Two narrow bumps on a flat plain: the slices cut through clearly shaped peaks.
  // Two narrow bumps on a flat plain: the slices cut through clearly shaped peaks.
  hills: {
    f: (x, y) => hill(x - 1, y) + 0.8 * hill(x + 1, y - 1),
    fx: (x, y) => (-(x - 1) * hill(x - 1, y) - 0.8 * (x + 1) * hill(x + 1, y - 1)) / WIDTH ** 2,
    fy: (x, y) => (-y * hill(x - 1, y) - 0.8 * (y - 1) * hill(x + 1, y - 1)) / WIDTH ** 2,
  },
  // A diagonal ridge: steep across it, level along it, so the two partials differ sharply.
  ridge: {
    f: (x, y) => Math.exp(-2 * (x - y) ** 2) * Math.exp(-((x + y) ** 2) / 16),
    fx: (x, y) => Math.exp(-2 * (x - y) ** 2 - (x + y) ** 2 / 16) * (-4 * (x - y) - (x + y) / 8),
    fy: (x, y) => Math.exp(-2 * (x - y) ** 2 - (x + y) ** 2 / 16) * (4 * (x - y) - (x + y) / 8),
  },
}
const AXIS = toFlat(linspace(-2.5, 2.5, 51))
const LINE = toFlat(linspace(-2.5, 2.5, 200))
const TANGENT = 0.7

/** An axis range that grows to cover each new fit of the data and never shrinks, so the axis holds still. */
function useHeldRange(fit: Range): Range {
  const [held, setHeld] = useState<Range>(fit)
  const next = unionRange([held, fit]) ?? fit
  if (next[0] !== held[0] || next[1] !== held[1]) setHeld(next)
  return next
}

/** A surface with two perpendicular slices through a point; each slice's slope there is one partial derivative. */
export function Slices() {
  const { values, set } = useParams({ name: 'hills' as keyof typeof FUNCTIONS })
  const [point, setPoint] = useState<Vec>([0.6, 0.4])
  const tokens = useTokens()
  const fn = FUNCTIONS[values.name]
  const [px, py] = point

  // The surface is painted once per function, not on every drag.
  const surface = useMemo(
    () =>
      heatmap(
        AXIS.map((y) => AXIS.map((x) => fn.f(x, y))),
        { x: AXIS, y: AXIS, ramp: palette.sequential, label: 'f' },
      ),
    [fn],
  )
  const fx = fn.fx(px, py)
  const fy = fn.fy(px, py)
  const f0 = fn.f(px, py)

  const lo = LINE[0]
  const hi = LINE[LINE.length - 1]
  const buildSurface = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          surface,
          lines([
            { name: 'slice y = y₀', x: [lo, hi], y: [py, py], colour: tokens.tab1 },
            { name: 'slice x = x₀', x: [px, px], y: [lo, hi], colour: tokens.tab2 },
          ]),
        ],
        { figure: fig, x: { label: 'x', limits: [lo, hi] }, y: { label: 'y', limits: [lo, hi] } },
      ),
    [surface, px, py, lo, hi, tokens],
  )

  const yRange: Range = [-0.1, 1.15]
  const sliceLayers = (along: 'x' | 'y') => {
    const ys = LINE.map((t) => (along === 'x' ? fn.f(t, py) : fn.f(px, t)))
    const at = along === 'x' ? px : py
    const slope = along === 'x' ? fx : fy
    return [
      lines([
        {
          name: along === 'x' ? 'f(x, y₀)' : 'f(x₀, y)',
          x: LINE,
          y: ys,
          colour: along === 'x' ? tokens.tab1 : tokens.tab2,
        },
        {
          name: 'tangent',
          x: [at - TANGENT, at + TANGENT],
          y: [f0 - TANGENT * slope, f0 + TANGENT * slope],
          colour: tokens.tab0,
          dash: 'dashed',
        },
      ]),
      points([{ name: 'point', x: [at], y: [f0], colour: tokens.fg }]),
    ]
  }
  const xSlice = useHeldRange(niceRange(padRange(extentOf([lo, hi, px - TANGENT, px + TANGENT]) ?? [lo, hi], 0.04)))
  const ySlice = useHeldRange(niceRange(padRange(extentOf([lo, hi, py - TANGENT, py + TANGENT]) ?? [lo, hi], 0.04)))
  const buildX = useCallback(
    (fig: Figure) =>
      cartesian(sliceLayers('x'), {
        figure: fig,
        x: { label: 'x', limits: xSlice },
        y: { label: 'f(x, y₀)', limits: yRange },
      }),
    // sliceLayers reads fn, the point and the slopes
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [fn, px, py, fx, f0, xSlice, tokens],
  )
  const buildY = useCallback(
    (fig: Figure) =>
      cartesian(sliceLayers('y'), {
        figure: fig,
        x: { label: 'y', limits: ySlice },
        y: { label: 'f(x₀, y)', limits: yRange },
      }),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [fn, px, py, fy, f0, ySlice, tokens],
  )

  const clamp = (v: number) => Math.round(Math.min(Math.max(v, AXIS[0]), AXIS[AXIS.length - 1]) * 100) / 100
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Partial derivatives are slopes of slices"
      caption="Drag the point on the surface. The orange line holds y fixed and the green line holds x fixed; the two charts below show the surface along each line. The slope of each slice at the point, drawn dashed, is one partial derivative. On the ridge the slice across it is steep while the slice along it is nearly level."
      controls={
        <Choice
          label="function"
          value={values.name}
          onChange={(v) => set({ name: v })}
          options={[
            { value: 'hills', label: 'two hills' },
            { value: 'ridge', label: 'ridge' },
          ]}
          width="auto"
        />
      }
      readouts={[
        { label: '(x₀, y₀)', value: `(${formatNumber(px)}, ${formatNumber(py)})` },
        { label: '∂f/∂x', value: formatNumber(fx) },
        { label: '∂f/∂y', value: formatNumber(fy) },
      ]}
    >
      <div className="grid gap-4 lg:grid-cols-[minmax(0,3fr)_minmax(0,2fr)]">
        <ResponsiveChart
          aspect={1.1}
          build={buildSurface}
          overlay={
            <DraggablePoints
              points={[point]}
              labels={['point']}
              colour={tokens.fg}
              onChange={(pts) => {
                const p = pts[0]
                if (p !== undefined) setPoint([clamp(p[0]), clamp(p[1])])
              }}
            />
          }
        />
        <div className="space-y-2">
          <ResponsiveChart aspect={1.5} narrowAspect={1.8} build={buildX} />
          <ResponsiveChart aspect={1.5} narrowAspect={1.8} build={buildY} />
        </div>
      </div>
    </FigureFrame>
  )
}
