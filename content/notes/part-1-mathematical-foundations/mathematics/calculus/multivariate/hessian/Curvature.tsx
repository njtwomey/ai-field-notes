import { useCallback, useMemo } from 'react'
import { cartesian, heatmap, vectorField } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggablePoints, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { linspace, toFlat } from 'omai-engine/tensor'
import palette from '@design/palette.json'

type Vec = [number, number]

const AXIS = toFlat(linspace(-2.5, 2.5, 61))
const ARROW = 1.6
/** Width of the plateau: f(h) = tanh(q(h) / SCALE), q = ½ hᵀHh. */
const SCALE = 1.5

/**
 * A surface whose Hessian at the origin is H = Q diag(λ₁, λ₂) Qᵀ. The surface is f(h) = S·tanh(½hᵀHh / S): near the
 * origin it equals the quadratic form, and far away it levels off, so the colour shows the shape instead of washing out.
 */
export function Curvature() {
  const { values: state, set } = useParams({ l1: 1.5, l2: 0.5, angle: 30 })
  const tokens = useTokens()

  const r = useMemo(() => {
    const t = (state.angle * Math.PI) / 180
    const q1: Vec = [Math.cos(t), Math.sin(t)]
    const q2: Vec = [-Math.sin(t), Math.cos(t)]
    const [a, b] = [state.l1, state.l2]
    // H = a q1 q1ᵀ + b q2 q2ᵀ.
    const H = [
      [a * q1[0] * q1[0] + b * q2[0] * q2[0], a * q1[0] * q1[1] + b * q2[0] * q2[1]],
      [a * q1[1] * q1[0] + b * q2[1] * q2[0], a * q1[1] * q1[1] + b * q2[1] * q2[1]],
    ]
    const quad = (x: number, y: number) => 0.5 * (H[0][0] * x * x + 2 * H[0][1] * x * y + H[1][1] * y * y)
    const z = AXIS.map((y) => AXIS.map((x) => SCALE * Math.tanh(quad(x, y) / SCALE)))
    const eps = 1e-9
    const kind =
      a > eps && b > eps
        ? 'minimum'
        : a < -eps && b < -eps
          ? 'maximum'
          : (a > eps && b < -eps) || (a < -eps && b > eps)
            ? 'saddle'
            : 'degenerate: test inconclusive'
    return { q1, q2, H, z, kind }
  }, [state.l1, state.l2, state.angle])

  const surface = useMemo(
    () =>
      heatmap(r.z, {
        x: AXIS,
        y: AXIS,
        ramp: [...palette.diverging.negative, palette.diverging.midpoint[tokens.mode], ...palette.diverging.positive],
        range: [-SCALE, SCALE],
        centre: 0,
        label: 'f − f(0)',
      }),
    [r.z, tokens.mode],
  )
  const tip1: Vec = [ARROW * r.q1[0], ARROW * r.q1[1]]
  // The tip of the first eigenvector turns the eigenbasis; its angle is taken modulo 180°, like the slider.
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          surface,
          vectorField(
            [
              { from: [0, 0], to: [ARROW * r.q1[0], ARROW * r.q1[1]], magnitude: 1 },
              { from: [0, 0], to: [ARROW * r.q2[0], ARROW * r.q2[1]], magnitude: 1 },
            ],
            { colour: tokens.fg, width: 2, head: 10 },
          ),
        ],
        { figure: fig, x: { label: 'h₁', limits: [-2.5, 2.5] }, y: { label: 'h₂', limits: [-2.5, 2.5] } },
      ),
    [surface, r.q1, r.q2, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Curvature from the Hessian"
      caption="The surface has Hessian $H$ at the origin, built from two eigenvalues $\lambda_1, \lambda_2$ and an eigenvector $q_1$ (drag its tip, or use the angle slider); $q_2$ is perpendicular. Red is above the value at the origin and blue below. Both eigenvalues positive: a minimum, red all round. Both negative: a maximum. Opposite signs: a saddle, rising along one eigenvector and falling along the other. A zero eigenvalue leaves a flat direction, where second derivatives cannot decide."
      controls={
        <>
          <NumberField
            label="eigenvalue λ₁"
            value={state.l1}
            onChange={(v) => set({ l1: v })}
            min={-2}
            max={2}
            step={0.05}
          />
          <NumberField
            label="eigenvalue λ₂"
            value={state.l2}
            onChange={(v) => set({ l2: v })}
            min={-2}
            max={2}
            step={0.05}
          />
          <NumberField
            label="angle of q₁ (degrees)"
            value={state.angle}
            onChange={(v) => set({ angle: v })}
            min={0}
            max={180}
            step={1}
          />
        </>
      }
      readouts={[
        {
          label: 'H',
          value: `[[${formatNumber(r.H[0][0])}, ${formatNumber(r.H[0][1])}], [${formatNumber(r.H[1][0])}, ${formatNumber(r.H[1][1])}]]`,
        },
        { label: 'det H', value: formatNumber(state.l1 * state.l2) },
        { label: 'trace H', value: formatNumber(state.l1 + state.l2) },
        { label: 'stationary point', value: r.kind },
      ]}
    >
      <div className="mx-auto w-full max-w-2xl">
        <ResponsiveChart
          aspect={1.6}
          narrowAspect={1.1}
          build={build}
          overlay={
            <DraggablePoints
              points={[tip1]}
              labels={['q₁']}
              colour={tokens.tab0}
              onChange={(pts) => {
                const p = pts[0]
                if (p === undefined) return
                const deg = (Math.atan2(p[1], p[0]) * 180) / Math.PI
                set({ angle: Math.round(((deg % 180) + 180) % 180) % 180 })
              }}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
