import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  Readouts,
  ResponsiveChart,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { grid, toDegrees } from '../_shared/geometry'

const ASPECT = 1.2
const CAP = 6
const TH_RANGE: [number, number] = [-1.5 * Math.PI, 1.5 * Math.PI]
const TH = grid(TH_RANGE[0], TH_RANGE[1], 721)
const COS = TH.map(Math.cos)
// sec θ = 1/cos θ, broken (NaN) where it leaves the view so the asymptotes are not joined.
const SEC = TH.map((t) => {
  const v = 1 / Math.cos(t)
  return Math.abs(v) > CAP ? NaN : v
})
const X = grid(-2, 2, 201)
const f = (x: number) => 0.25 * x * x * x - x + 1
const df = (x: number) => 0.75 * x * x - 1
const FX = X.map(f)

/**
 * The two meanings of "secant". Left: the secant function sec θ = 1/cos θ, a number attached to an angle. Right: a
 * secant line, the line through two points of a curve, whose slope is the difference quotient.
 */
export function TwoSecants() {
  const { values, set } = useParams({ theta: 1, a: -0.5, b: 1.5 })
  const { theta, a, b } = values
  const tokens = useTokens()
  const sec = 1 / Math.cos(theta)

  const line = useMemo(() => {
    const h = b - a
    const slope = Math.abs(h) > 1e-9 ? (f(b) - f(a)) / h : df(a)
    return { slope, y: X.map((x) => f(a) + slope * (x - a)), tangent: X.map((x) => f(a) + df(a) * (x - a)) }
  }, [a, b])
  const alpha = Math.atan(line.slope)

  const buildSec = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'cos θ', x: TH, y: COS, colour: tokens.muted, dash: 'dashed' },
            { name: 'sec θ', x: TH, y: SEC, colour: tokens.tab0 },
          ]),
          ...(Math.abs(sec) <= CAP
            ? [points([{ name: '(θ, sec θ)', x: [theta], y: [sec], colour: tokens.fg, size: 8 }])]
            : []),
        ],
        {
          figure: fig,
          title: 'secant function sec θ = 1/cos θ',
          x: { label: 'θ (rad)', limits: TH_RANGE },
          y: { label: 'value', limits: [-CAP, CAP] },
        },
      ),
    [theta, sec, tokens],
  )

  const buildLine = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'y = f(x)', x: X, y: FX, colour: tokens.fg },
            { name: 'tangent at a', x: X, y: line.tangent, colour: tokens.muted, dash: 'dashed' },
            { name: 'secant line', x: X, y: line.y, colour: tokens.tab1 },
          ]),
          points([{ name: 'the two points', x: [a, b], y: [f(a), f(b)], colour: tokens.tab1, size: 8 }]),
        ],
        {
          figure: fig,
          title: 'secant line of a curve',
          x: { label: 'x', limits: [-2, 2] },
          y: { label: 'y', limits: [-1, 3] },
        },
      ),
    [line, a, b, tokens],
  )

  const groups = [
    {
      title: 'secant function',
      items: [
        { label: 'cos θ', value: formatNumber(Math.cos(theta)) },
        { label: 'sec θ', value: Math.abs(sec) < 1e6 ? formatNumber(sec) : 'undefined' },
      ],
    },
    {
      title: 'secant line',
      items: [
        { label: 'slope (f(b) − f(a))/(b − a)', value: formatNumber(line.slope) },
        { label: 'inclination α', value: `${formatNumber(toDegrees(alpha))}°` },
        { label: 'tan α', value: formatNumber(Math.tan(alpha)) },
        { label: 'tangent slope f′(a)', value: formatNumber(df(a)) },
      ],
    },
  ]

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Two meanings of secant"
      caption="Left: the secant function $\sec\theta = 1/\cos\theta$ (blue) with $\cos\theta$ (dashed). Drag $\theta$: $\sec\theta$ is large where $\cos\theta$ is small and undefined where $\cos\theta = 0$, at odd multiples of $\pi/2$. Right: a secant line of the curve $y = x^3/4 - x + 1$, the line through the points above $a$ and $b$; drag either vertical line. Its slope is the difference quotient $(f(b) - f(a))/(b - a)$, and that slope is the tangent of the angle $\alpha$ the line makes with the $x$-axis. Bring $b$ towards $a$ and the secant line turns into the dashed tangent line at $a$, whose slope is the derivative $f'(a)$. Nothing on the right involves $1/\cos$: the two uses share only the Latin secare, to cut."
      controls={
        <>
          <NumberField
            label="angle θ (rad)"
            value={theta}
            onChange={(v) => set({ theta: v })}
            min={TH_RANGE[0]}
            max={TH_RANGE[1]}
            step={0.01}
          />
          <NumberField label="first point a" value={a} onChange={(v) => set({ a: v })} min={-2} max={2} step={0.01} />
          <NumberField label="second point b" value={b} onChange={(v) => set({ b: v })} min={-2} max={2} step={0.01} />
        </>
      }
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart
          aspect={ASPECT}
          build={buildSec}
          overlay={
            <DraggableLine
              colour={tokens.tab2}
              axis="x"
              value={theta}
              onChange={(v) => set({ theta: v })}
              min={TH_RANGE[0]}
              max={TH_RANGE[1]}
              step={0.01}
              label="θ"
            />
          }
        />
        <ResponsiveChart
          aspect={ASPECT}
          build={buildLine}
          overlay={
            <>
              <DraggableLine
                colour={tokens.tab2}
                axis="x"
                value={a}
                onChange={(v) => set({ a: v })}
                min={-2}
                max={2}
                step={0.01}
                label="a"
              />
              <DraggableLine
                colour={tokens.tab2}
                axis="x"
                value={b}
                onChange={(v) => set({ b: v })}
                min={-2}
                max={2}
                step={0.01}
                label="b"
              />
            </>
          }
        />
      </div>
      <div className="mt-3 grid gap-3 sm:grid-cols-2">
        {groups.map((group) => (
          <div key={group.title}>
            <p className="mb-1 text-xs font-medium text-muted-foreground">{group.title}</p>
            <Readouts items={group.items} />
          </div>
        ))}
      </div>
    </FigureFrame>
  )
}
