import { useCallback, useMemo } from 'react'
import { cartesian, lines, points, polygons } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  NumberField,
  onCircle,
  Player,
  ResponsiveChart,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { ReadoutGroups, useKeptPlayback } from '../_shared/figure'
import { eccentricAnomaly, trueFromEccentric } from './anomalies'

const fmt = (v: number) => formatNumber(v)
const deg = (v: number) => `${fmt(v)} rad (${((v * 180) / Math.PI).toFixed(1)}°)`
const TAU = 2 * Math.PI
/** Player frames over one orbit: the mean anomaly runs from 0 to 2π in equal steps of time. */
const FRAMES = 360
const ARC = 240

export function AnomalyDiagram() {
  const tk = useTokens()
  const { values, set } = useParams({ e: 0.6 })
  const { e } = values
  const playback = useKeptPlayback(FRAMES + 1)
  const frame = playback.frame
  const { seek } = playback
  const M = (TAU * frame) / FRAMES
  const { E, steps } = useMemo(() => eccentricAnomaly(e, M), [e, M])
  const nu = trueFromEccentric(e, E)
  const b = Math.sqrt(1 - e * e)
  const focus: [number, number] = [e, 0]

  const ellipse = useMemo(() => {
    const t = Array.from({ length: ARC + 1 }, (_, i) => (TAU * i) / ARC)
    return { x: t.map(Math.cos), y: t.map((s) => b * Math.sin(s)), cx: t.map(Math.cos), cy: t.map(Math.sin) }
  }, [b])

  // The area swept from the focus since pericentre: the focus, then the ellipse from E = 0 to the current E.
  const swept = useMemo(() => {
    const n = Math.max(2, Math.ceil((ARC * E) / TAU))
    const pts: (readonly [number, number])[] = [[e, 0]]
    for (let i = 0; i <= n; i++) {
      const s = (E * i) / n
      pts.push([Math.cos(s), b * Math.sin(s)])
    }
    return pts
  }, [E, b, e])
  const sweptFraction = (E - e * Math.sin(E)) / TAU

  const P: [number, number] = [Math.cos(E), b * Math.sin(E)]
  const Q: [number, number] = [Math.cos(E), Math.sin(E)]
  const mean: [number, number] = [Math.cos(M), Math.sin(M)]
  const r = 1 - e * Math.cos(E)

  const construction = [
    { from: [0, 0], to: Q },
    { from: Q, to: [Q[0], 0] },
    { from: [0, 0], to: mean },
    { from: [-1, 0], to: [1, 0] },
  ] as const

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          polygons([
            { name: 'area swept since pericentre', points: swept, colour: tk.tab0, opacity: 0.18, edges: false },
          ]),
          lines([
            { name: 'auxiliary circle', x: ellipse.cx, y: ellipse.cy, colour: tk.muted, dash: 'dashed' },
            { name: 'orbit', x: ellipse.x, y: ellipse.y, colour: tk.tab0 },
            {
              name: 'construction',
              x: construction.flatMap((s) => [s.from[0], s.to[0], NaN]),
              y: construction.flatMap((s) => [s.from[1], s.to[1], NaN]),
              colour: tk.muted,
              width: 1,
            },
            { name: 'radius from the focus', x: [focus[0], P[0]], y: [focus[1], P[1]], colour: tk.tab0, width: 2 },
          ]),
          points([
            { name: 'centre and focus', x: [0, e], y: [0, 0], labels: ['C', 'F'], colour: tk.fg, size: 7 },
            { name: 'eccentric point Q', x: [Q[0]], y: [Q[1]], labels: ['Q'], colour: tk.tab1, size: 8 },
            { name: 'body P', x: [P[0]], y: [P[1]], labels: ['P'], colour: tk.tab0, size: 10 },
            { x: [mean[0]], y: [mean[1]], labels: ['M'], symbol: 'none', labelOffset: [8, -10], labelColour: tk.fg },
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: 'x / a', limits: [-1.25, 1.25] },
          y: { label: 'y / a', limits: [-1.25, 1.25] },
        },
      ),
    [swept, ellipse, construction, focus, P, Q, mean, e, tk],
  )

  return (
    <FigureFrame
      title="Mean, eccentric and true anomaly"
      width="fill"
      height="auto"
      playback={playback}
      controls={
        <div className="flex w-full flex-col gap-3">
          <NumberField
            label="eccentricity e"
            value={e}
            onChange={(v) => set({ e: v })}
            min={0}
            max={0.95}
            step={0.01}
          />
          <div className="flex flex-col gap-1">
            <span className="text-xs text-muted-foreground">time since pericentre</span>
            <Player controller={playback} stamp={(i) => `t/T = ${(i / FRAMES).toFixed(3)}`} />
          </div>
        </div>
      }
      caption="An ellipse with semi-major axis a = 1 and eccentricity e, its auxiliary circle (dashed) and the attracting mass at the focus F. Play to move time on; the mean point M runs round the circle at a constant rate, and dragging it sets the time. The eccentric point Q is on the circle directly above or below the body P. The true anomaly ν is the angle at the focus from pericentre (the right end of the major axis) to P. The shaded area swept from F grows in proportion to time, so its share of the ellipse equals M/2π, which is Kepler's equation."
    >
      <div className="flex flex-col gap-3">
        <div className="mx-auto w-full max-w-xl">
          <ResponsiveChart
            square
            build={build}
            overlay={
              <DraggablePoints
                points={[mean]}
                constrain={onCircle([0, 0], 1)}
                onChange={(pts) => {
                  const p = pts[0]
                  if (!p) return
                  const angle = (Math.atan2(p[1], p[0]) + TAU) % TAU
                  seek(Math.round((angle / TAU) * FRAMES))
                }}
                colour={tk.fg}
                labels={['M']}
              />
            }
          />
        </div>
        <ReadoutGroups
          groups={[
            {
              title: 'anomalies',
              items: [
                { label: 'mean anomaly M = 2π t/T', value: deg(M) },
                { label: 'eccentric anomaly E', value: deg(E) },
                { label: 'true anomaly ν', value: deg(nu) },
              ],
            },
            {
              title: 'checks',
              items: [
                { label: 'distance r/a = 1 − e cos E', value: fmt(r) },
                { label: 'swept area / ellipse area', value: fmt(sweptFraction) },
                { label: 'M / 2π', value: fmt(M / TAU) },
                { label: 'Newton steps from E₀ = π', value: steps },
              ],
            },
          ]}
        />
      </div>
    </FigureFrame>
  )
}
