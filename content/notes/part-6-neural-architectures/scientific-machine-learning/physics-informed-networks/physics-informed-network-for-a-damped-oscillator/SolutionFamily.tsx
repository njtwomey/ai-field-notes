import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  alongAxis,
  DraggablePoints,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'

const OMEGA = 15
/** Where the velocity handle sits: a short step along the tangent at t = 0. */
const H = 0.06
const ts = Array.from({ length: 201 }, (_, i) => i / 200)

/**
 * The solution of x″ + 2ζω₀x′ + ω₀²x = 0 (underdamped) from x(0) = x₀ and x′(0) = v₀:
 * x(t) = e^{−ζω₀t}(x₀ cos ω_d t + ((v₀ + ζω₀x₀)/ω_d) sin ω_d t).
 */
function solution(zeta: number, x0: number, v0: number) {
  const wd = OMEGA * Math.sqrt(1 - zeta * zeta)
  const b = (v0 + zeta * OMEGA * x0) / wd
  return (t: number) => Math.exp(-zeta * OMEGA * t) * (x0 * Math.cos(wd * t) + b * Math.sin(wd * t))
}

const clampX0 = (y: number) => Math.max(-1.2, Math.min(1.2, Math.round(y * 100) / 100))
const clampV0 = (v: number) => Math.max(-20, Math.min(20, Math.round(v * 10) / 10))

/** The equation alone admits a two-parameter family of motions; the starting position and velocity pick one member. */
export function SolutionFamily() {
  const { values, set } = useParams({ zeta: 0.2, x0: 1, v0: 0 })
  const { zeta, x0, v0 } = values
  const t = useTokens()
  const view = useMemo(() => {
    // Other members of the family: the same equation from a fan of starting points and velocities.
    const family = [-1, -0.5, 0.5, 1].flatMap((a) => [-12, 0, 12].map((v) => ts.map(solution(zeta, a, v))))
    const chosen = ts.map(solution(zeta, x0, v0))
    const wd = OMEGA * Math.sqrt(1 - zeta * zeta)
    const b = (v0 + zeta * OMEGA * x0) / wd
    return { family, chosen, amplitude: Math.hypot(x0, b), phase: Math.atan2(b, x0), wd }
  }, [zeta, x0, v0])
  const slopeEnd = x0 + H * v0

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            // All family members as one curve broken by NaN: one legend entry.
            {
              name: 'other members',
              x: view.family.flatMap(() => [...ts, Number.NaN]),
              y: view.family.flatMap((y) => [...y, Number.NaN]),
              colour: t.muted,
              width: 1,
            },
            { x: [0, 1], y: [0, 0], colour: t.muted, dash: 'dashed' },
            { name: 'chosen member', x: ts, y: view.chosen, colour: t.tab0, width: 2.5 },
            { x: [0, H], y: [x0, slopeEnd], colour: t.tab2, width: 1 },
          ]),
          points([
            {
              x: [0, H],
              y: [x0, slopeEnd],
              labels: ['$x(0)$', "$x'(0)$"],
              symbol: 'none',
              labelOffset: [10, -12],
              labelColour: t.fg,
            },
          ]),
        ],
        { figure: fig, x: { label: '$t$', limits: [0, 1] }, y: { label: '$x$', limits: [-1.6, 1.6] } },
      ),
    [view, x0, slopeEnd, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The equation fixes the shape, the conditions fix the member"
      caption={`Grey: solutions of $x'' + 2\\zeta\\omega_0 x' + \\omega_0^2 x = 0$ with $\\omega_0$ = ${OMEGA}, from twelve different starting positions and velocities. All of them have zero residual. Coloured: the member through the chosen starting position and velocity. Drag the dot at $t = 0$ to set $x(0)$ and the second dot to set the slope $x'(0)$. The damping ratio sets how fast every member decays and how often it swings, the same for all of them; the two conditions set the amplitude and phase. The zero function is a member too, which is why a network trained on the residual alone collapses to $x = 0$.`}
      controls={
        <>
          <NumberField
            label="damping ratio $\zeta$"
            value={zeta}
            onChange={(v) => set({ zeta: v })}
            min={0.02}
            max={0.6}
            step={0.02}
          />
          <NumberField label="$x(0)$" value={x0} onChange={(v) => set({ x0: v })} min={-1.2} max={1.2} step={0.01} />
          <NumberField label="$x'(0)$" value={v0} onChange={(v) => set({ v0: v })} min={-20} max={20} step={0.1} />
        </>
      }
      readouts={[
        { label: "$x(0), x'(0)$", value: `${formatNumber(x0)}, ${formatNumber(v0)}` },
        { label: 'amplitude $A$', value: formatNumber(view.amplitude) },
        { label: 'phase $\\varphi$', value: `${formatNumber(view.phase)} rad` },
        { label: 'damped frequency $\\omega_d$', value: formatNumber(view.wd) },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 280}
        narrowAspect={350 / 280}
        build={build}
        overlay={
          <>
            <DraggablePoints
              points={[[0, x0]]}
              constrain={alongAxis('y', 0)}
              colour={t.tab0}
              labels={['x(0)']}
              onChange={(pts) => {
                const p = pts[0]
                if (p) set({ x0: clampX0(p[1]) })
              }}
            />
            <DraggablePoints
              points={[[H, slopeEnd]]}
              constrain={alongAxis('y', H)}
              colour={t.tab2}
              labels={['x′(0)']}
              onChange={(pts) => {
                const p = pts[0]
                if (p) set({ v0: clampV0((p[1] - x0) / H) })
              }}
            />
          </>
        }
      />
    </FigureFrame>
  )
}
