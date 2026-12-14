import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, Player, ResponsiveChart, useParams, usePlayback, useTokens, Select } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { arrows, circle, grid, TAU, toDegrees } from '../_shared/geometry'

type Shape = 'cardioid' | 'rose' | 'spiral' | 'circle'
const STEPS = 360
const VIEW: [number, number] = [-2.3, 2.3]
// The site's walk-throughs play 60 positions per second; usePlayback defaults to 10.
const FPS = 60

const SHAPES: Record<Shape, { label: string; r: (t: number) => number; turns: number; rRange: [number, number] }> = {
  cardioid: { label: 'cardioid r = 1 + cos θ', r: (t) => 1 + Math.cos(t), turns: 1, rRange: [-0.2, 2.2] },
  rose: { label: 'three-petal rose r = 2 cos 3θ', r: (t) => 2 * Math.cos(3 * t), turns: 1, rRange: [-2.2, 2.2] },
  spiral: { label: 'spiral r = θ / 2π', r: (t) => t / TAU, turns: 2, rRange: [0, 2.2] },
  circle: { label: 'circle r = 2 cos θ', r: (t) => 2 * Math.cos(t), turns: 0.5, rRange: [-2.2, 2.2] },
}
const OPTIONS = (Object.keys(SHAPES) as Shape[]).map((k) => ({ value: k, label: SHAPES[k].label }))

// The polar grid: circles of radius 0.5, 1, 1.5, 2 and rays every 30°, as one curve broken by NaN.
const GRID = (() => {
  const x: number[] = []
  const y: number[] = []
  for (const r of [0.5, 1, 1.5, 2]) {
    const c = circle(r)
    x.push(...c.x, NaN)
    y.push(...c.y, NaN)
  }
  for (let k = 0; k < 12; k++) {
    const a = (k * Math.PI) / 6
    x.push(0, 2.2 * Math.cos(a), NaN)
    y.push(0, 2.2 * Math.sin(a), NaN)
  }
  return { x, y }
})()

/**
 * A polar curve r = f(θ) traced as θ sweeps. Left: the point (r cos θ, r sin θ) in the plane, with its radius arrow.
 * Right: the same function as an ordinary graph of r against θ.
 */
export function PolarCurves() {
  const { values, set } = useParams<{ shape: Shape }>({ shape: 'cardioid' })
  const spec = SHAPES[values.shape]
  const tokens = useTokens()
  const playback = usePlayback(STEPS + 1, { fps: FPS })
  const step = playback.frame

  const full = useMemo(() => {
    const t = grid(0, spec.turns * TAU, STEPS + 1)
    const r = t.map(spec.r)
    return { t, r, x: r.map((ri, i) => ri * Math.cos(t[i] ?? 0)), y: r.map((ri, i) => ri * Math.sin(t[i] ?? 0)) }
  }, [spec])

  const theta = full.t[step] ?? 0
  const r = full.r[step] ?? 0
  const p: [number, number] = [r * Math.cos(theta), r * Math.sin(theta)]
  const traced = useMemo(
    () => ({
      x: full.x.slice(0, step + 1),
      y: full.y.slice(0, step + 1),
      t: full.t.slice(0, step + 1),
      r: full.r.slice(0, step + 1),
    }),
    [full, step],
  )

  const buildPlane = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'polar grid', x: GRID.x, y: GRID.y, colour: tokens.muted, width: 0.5 },
            { name: 'whole curve', x: full.x, y: full.y, colour: tokens.muted, dash: 'dashed' },
            // The ray at angle θ, drawn even when r < 0 sends the point the opposite way.
            {
              name: 'ray at θ',
              x: [0, 2.2 * Math.cos(theta)],
              y: [0, 2.2 * Math.sin(theta)],
              colour: tokens.tab1,
              dash: 'dashed',
            },
            { name: 'traced', x: traced.x, y: traced.y, colour: tokens.tab0, width: 3 },
          ]),
          ...arrows([{ from: [0, 0], to: [r * Math.cos(theta), r * Math.sin(theta)], colour: tokens.fg }]),
        ],
        {
          figure: fig,
          title: 'the plane',
          aspect: 'equal',
          legend: false,
          x: { label: 'x', limits: VIEW },
          y: { label: 'y', limits: VIEW },
        },
      ),
    [full, traced, theta, r, tokens],
  )

  const buildGraph = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'r = f(θ)', x: full.t, y: full.r, colour: tokens.muted },
            { name: 'traced', x: traced.t, y: traced.r, colour: tokens.tab0, width: 3 },
          ]),
          points([{ name: 'now', x: [theta], y: [r], colour: tokens.fg, size: 8 }]),
        ],
        {
          figure: fig,
          title: 'r against θ',
          legend: false,
          x: { label: 'θ (rad)', limits: [0, spec.turns * TAU] },
          y: { label: 'r', limits: spec.rRange },
        },
      ),
    [full, traced, theta, r, spec, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Tracing a polar curve"
      playback={playback}
      controls={
        <>
          <Select label="curve" value={values.shape} options={OPTIONS} onChange={(v) => set({ shape: v })} />
          <div className="w-full">
            <Player controller={playback} stamp={(k) => `θ = ${formatNumber(full.t[k] ?? 0)} rad`} />
          </div>
        </>
      }
      caption="Play or scrub $\theta$. The dashed ray is the direction at angle $\theta$; the point sits on it at distance $r = f(\theta)$ from the origin, and the left plot traces the curve it draws. The right plot shows the same function as an ordinary graph of $r$ against $\theta$. Where $r$ is negative (the rose, and the circle $r = 2\cos\theta$ past $\theta = \pi/2$), the point lies on the opposite ray, behind the origin. The circle $r = 2\cos\theta$ is traced completely by $\theta \in [0, \pi]$; the three-petal rose by $\theta \in [0, \pi]$ as well, and the second half of its sweep retraces it."
      readouts={[
        { label: 'θ', value: `${formatNumber(theta)} rad = ${formatNumber(toDegrees(theta))}°` },
        { label: 'r = f(θ)', value: formatNumber(r) },
        { label: 'x = r cos θ', value: formatNumber(p[0]) },
        { label: 'y = r sin θ', value: formatNumber(p[1]) },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart square build={buildPlane} />
        <ResponsiveChart square build={buildGraph} />
      </div>
    </FigureFrame>
  )
}
