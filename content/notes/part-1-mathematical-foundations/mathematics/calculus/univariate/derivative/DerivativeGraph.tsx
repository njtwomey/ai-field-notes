import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  DraggablePoints,
  FigureFrame,
  onGraph,
  ResponsiveChart,
  useParams,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { expit } from 'omai-engine/numerics/special'
import { item } from 'omai-engine/tensor'

type Fn = {
  label: string
  f: (x: number) => number
  /** The derivative, or NaN where it does not exist (which breaks the curve). */
  df: (x: number) => number
  range: [number, number]
  dRange: [number, number]
}

const sigmoid = (x: number) => item(expit(x))

const FUNCTIONS = {
  cubic: { label: 'x³ − 3x', f: (x) => x ** 3 - 3 * x, df: (x) => 3 * x * x - 3, range: [-5, 5], dRange: [-4, 12] },
  sin: { label: 'sin x', f: Math.sin, df: Math.cos, range: [-1.5, 1.5], dRange: [-1.5, 1.5] },
  bump: {
    label: 'x² e⁻ˣ',
    f: (x) => x * x * Math.exp(-x),
    df: (x) => x * Math.exp(-x) * (2 - x),
    range: [-0.5, 3],
    dRange: [-2, 2],
  },
  sigmoid: {
    label: 'σ(x) = 1 / (1 + e⁻ˣ)',
    f: sigmoid,
    df: (x) => sigmoid(x) * (1 - sigmoid(x)),
    range: [-0.2, 1.2],
    dRange: [-0.1, 0.4],
  },
  abs: {
    label: '|x|',
    f: Math.abs,
    df: (x) => (Math.abs(x) < 1e-9 ? NaN : Math.sign(x)),
    range: [-0.5, 3.5],
    dRange: [-1.5, 1.5],
  },
} satisfies Record<string, Fn>

type Name = keyof typeof FUNCTIONS

const DOMAIN: [number, number] = [-3, 3]
const XS = Array.from({ length: 401 }, (_, i) => DOMAIN[0] + ((DOMAIN[1] - DOMAIN[0]) * i) / 400)
const ZERO = XS.map(() => 0)
/** Half-width of the tangent segment drawn at a. */
const REACH = 0.8

/** `a` as its slider kept it: inside [−2.8, 2.8] on a grid of 0.02. */
const snapA = (v: number) => Number((Math.round(Math.min(2.8, Math.max(-2.8, v)) / 0.02) * 0.02).toFixed(2))

/** The slope of f at each x, plotted as a height: the graph of f' under the graph of f. */
export function DerivativeGraph() {
  // `a` is set on the chart only (the point on the top panel, the line on the bottom one).
  const { values, set } = useParams({ name: 'cubic' as Name, a: -1.5 })
  const tokens = useTokens()
  const fn: Fn = FUNCTIONS[values.name]
  const { a } = values
  const setA = (v: number) => set({ a: snapA(v) })

  const fx = useMemo(() => XS.map(fn.f), [fn])
  const dfx = useMemo(() => XS.map(fn.df), [fn])
  const fa = fn.f(a)
  const da = fn.df(a)

  const buildTop = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: `f(x) = ${fn.label}`, x: XS, y: fx, colour: tokens.fg },
            ...(Number.isFinite(da)
              ? [
                  {
                    name: 'tangent at a',
                    x: [a - REACH, a + REACH],
                    y: [fa - da * REACH, fa + da * REACH],
                    colour: tokens.tab1,
                    width: 3,
                  },
                ]
              : []),
          ]),
        ],
        { figure: fig, x: { label: 'x', limits: DOMAIN }, y: { label: 'f(x)', limits: fn.range }, tooltip: 'axis' },
      ),
    [fn, fx, a, fa, da, tokens],
  )
  const buildBottom = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { x: XS, y: ZERO, colour: tokens.muted, dash: 'dashed' },
            { name: "f'(x)", x: XS, y: dfx, colour: tokens.tab0 },
          ]),
          ...(Number.isFinite(da) ? [points([{ name: "f'(a)", x: [a], y: [da], colour: tokens.tab1, size: 9 }])] : []),
        ],
        { figure: fig, x: { label: 'x', limits: DOMAIN }, y: { label: "f'(x)", limits: fn.dRange }, tooltip: 'axis' },
      ),
    [fn, dfx, a, da, tokens],
  )

  const trend = !Number.isFinite(da)
    ? 'kink: no derivative'
    : Math.abs(da) < 0.02
      ? 'flat (stationary point)'
      : da > 0
        ? 'increasing'
        : 'decreasing'

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The derivative as a function"
      caption="Top: $f$ with its tangent at $a$. Bottom: $f'$, whose height at each $x$ is the slope of $f$ there. Drag the point on the top panel or the vertical line on the bottom one to move $a$. Where $f$ rises, $f'$ is above zero; where $f$ falls, $f'$ is below zero; at a peak or a trough of $f$ the tangent is flat and $f'$ crosses zero. For $|x|$ the slope jumps from $-1$ to $+1$ at 0, so $f'$ has a gap there."
      controls={
        <Select
          label="function f(x)"
          value={values.name}
          onChange={(v) => set({ name: v })}
          options={(Object.keys(FUNCTIONS) as Name[]).map((value) => ({ value, label: FUNCTIONS[value].label }))}
        />
      }
      readouts={[
        { label: 'f(a)', value: formatNumber(fa) },
        { label: "f'(a), the tangent's slope", value: Number.isFinite(da) ? formatNumber(da) : '—' },
        { label: 'f at a', value: trend },
      ]}
    >
      <div className="flex flex-col gap-2">
        <ResponsiveChart
          aspect={2.6}
          narrowAspect={1.6}
          build={buildTop}
          overlay={
            <DraggablePoints
              points={[[a, fa]]}
              labels={['a']}
              colour={tokens.tab2}
              constrain={onGraph(fn.f, [-2.8, 2.8])}
              onChange={(pts) => {
                const p = pts[0]
                if (p !== undefined) setA(p[0])
              }}
            />
          }
        />
        <ResponsiveChart
          aspect={2.6}
          narrowAspect={1.6}
          build={buildBottom}
          overlay={
            <DraggableLine
              colour={tokens.tab2}
              axis="x"
              value={a}
              onChange={setA}
              min={-2.8}
              max={2.8}
              step={0.02}
              label="a"
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
