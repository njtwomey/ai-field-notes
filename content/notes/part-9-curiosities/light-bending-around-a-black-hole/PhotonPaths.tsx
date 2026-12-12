import { useCallback, useMemo } from 'react'
import { cartesian, lines, polygons } from 'omai-render/charts'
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
import { ReadoutGroups } from '../_shared/figure'
import {
  B_CRIT,
  deflection,
  HORIZON,
  ISCO,
  PHOTON_SPHERE,
  rayFromInfinity,
  rayPoints,
  strongDeflection,
  weakDeflection,
} from './blackHole'

const VIEW_X = 14
const VIEW_Y = 10
/** Ray points farther than this from the hole are not drawn. */
const R_DRAW = 40
/** The handle sits on the incoming asymptote at this x. */
const HANDLE_X = -12
const B_MIN = 0.1
const B_MAX = 9.5
/** The fan of background rays, drawn above and mirrored below the axis. */
const FAN = [1, 2, 3, 4, 5, 6, 7, 8, 9]
/** RK4 step in φ and the largest azimuth followed: three turns. */
const STEP = 0.01
const PHI_MAX = 6 * Math.PI

const circle = (r: number) => {
  const a = Array.from({ length: 181 }, (_, i) => (2 * Math.PI * i) / 180)
  return { x: a.map((v) => r * Math.cos(v)), y: a.map((v) => r * Math.sin(v)) }
}
const HORIZON_C = circle(HORIZON)
const PHOTON_C = circle(PHOTON_SPHERE)
const ISCO_C = circle(ISCO)
const HORIZON_POINTS = HORIZON_C.x.map((x, i) => [x, HORIZON_C.y[i]] as const)

const deg = (a: number) => (Number.isFinite(a) ? `${((a * 180) / Math.PI).toFixed(1)}°` : '–')
const fmt = (v: number) => (Number.isFinite(v) ? formatNumber(v) : '–')

/**
 * Rays from the left past a Schwarzschild black hole, each integrated from the orbit equation u'' = 3u² − u with RK4
 * in φ: the dragged ray in colour over a fixed fan.
 */
export function PhotonPaths() {
  const tk = useTokens()
  const { values, set } = useParams({ b: 5.3 })
  const b = values.b

  const fan = useMemo(() => {
    const x: number[] = []
    const y: number[] = []
    for (const fb of FAN) {
      const ray = rayFromInfinity(fb, STEP, PHI_MAX)
      for (const side of [1, -1]) {
        const p = rayPoints(ray, R_DRAW, side)
        x.push(...p.x, NaN)
        y.push(...p.y, NaN)
      }
    }
    return { x, y }
  }, [])
  const ray = useMemo(() => rayFromInfinity(b, STEP, PHI_MAX), [b])
  const path = useMemo(() => rayPoints(ray, R_DRAW, 1), [ray])
  const exact = useMemo(() => deflection(b), [b])

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'fan of rays', x: fan.x, y: fan.y, colour: tk.muted, width: 1, opacity: 0.45 },
            { name: 'r = 6 (ISCO)', x: ISCO_C.x, y: ISCO_C.y, colour: tk.muted },
            { name: 'photon sphere r = 3', x: PHOTON_C.x, y: PHOTON_C.y, colour: tk.fg, dash: 'dashed' },
          ]),
          polygons([{ name: 'horizon r = 2', points: HORIZON_POINTS, colour: tk.fg, opacity: 1, edges: false }]),
          lines([
            { name: 'incoming asymptote y = b', x: [-VIEW_X, 0], y: [b, b], colour: tk.muted, dash: 'dashed' },
            { name: 'the dragged ray', x: path.x, y: path.y, colour: tk.tab0 },
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: 'x (units of M)', limits: [-VIEW_X, VIEW_X] },
          y: { label: 'y', limits: [-VIEW_Y, VIEW_Y] },
        },
      ),
    [fan, b, path, tk],
  )

  return (
    <FigureFrame
      title="Photon paths past a black hole"
      width="fill"
      height="auto"
      controls={
        <NumberField
          label="impact parameter b (units of M)"
          value={b}
          onChange={(v) => set({ b: v })}
          min={B_MIN}
          max={B_MAX}
          ladder={[3, 5.2, 5.21, 5.3, 6, 9]}
          slider={false}
        />
      }
      caption={
        <>
          Units G = c = M = 1, so the horizon (black disc) is at r = 2, the photon sphere (dashed) at r = 3 and the
          innermost stable circular orbit (grey) at r = 6. Rays arrive from the left, parallel to the x-axis, at height
          b, the impact parameter; each is the orbit equation u&apos;&apos; = 3u² − u integrated with RK4 in the azimuth
          φ. Drag the handle on the incoming ray, or type b, to move the coloured ray. Rays with b below b_c ≈ 5.196
          cross the horizon. Rays just above b_c circle the photon sphere before leaving: try b = 5.2 (one and a half
          turns) and b = 5.21. The readouts set the exact deflection against the weak-field value 4/b, which is good for
          large b, and the strong-field logarithm, which is good near b_c.
        </>
      }
    >
      <div className="flex flex-col gap-3">
        <ResponsiveChart
          aspect={1.4}
          build={build}
          overlay={
            <DraggablePoints
              points={[[HANDLE_X, b]]}
              constrain={alongAxis('x', HANDLE_X)}
              onChange={(pts) => {
                const p = pts[0]
                if (p) set({ b: Math.min(B_MAX, Math.max(B_MIN, Math.abs(p[1]))) })
              }}
              colour={tk.tab0}
              labels={['b']}
            />
          }
        />
        <ReadoutGroups
          groups={[
            {
              title: 'the ray',
              items: [
                { label: 'b − b_c (b_c = 3√3 ≈ 5.196)', value: fmt(b - B_CRIT) },
                { label: 'fate', value: exact.fate },
                { label: 'closest approach r₀', value: fmt(exact.closest) },
                { label: 'azimuth swept, in turns', value: fmt(exact.turns) },
                { label: 'first-integral error along the RK4 ray', value: fmt(ray.residual) },
              ],
            },
            {
              title: 'deflection',
              items: [
                { label: 'deflection α', value: `${deg(exact.alpha)} (${fmt(exact.alpha)} rad)` },
                { label: 'weak field 4/b', value: `${deg(weakDeflection(b))} (${fmt(weakDeflection(b))} rad)` },
                { label: 'strong field ln(3.4823 / (b − b_c))', value: fmt(strongDeflection(b)) },
              ],
            },
          ]}
        />
      </div>
    </FigureFrame>
  )
}
