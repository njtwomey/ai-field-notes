import { useCallback, useMemo } from 'react'
import { cartesian, lines, points, polygons, vectorField, type Polygon } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  inBox,
  Player,
  ResponsiveChart,
  Toggle,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { ReadoutGroups, useKeptPlayback } from '../_shared/figure'
import { conic, elements, integrateOrbit, polygonArea, upTo, type V2 } from './kepler'

const fmt = (v: number) => (Number.isFinite(v) ? formatNumber(v) : '∞')

/** Frames of the Player over the integrated run. */
const FRAMES = 240
/** The number of equal time slices shaded for the second law. */
const SLICES = 12
/** The view is the square [−VIEW, VIEW]²; an unbound orbit is followed to EXIT. */
const VIEW = 2.5
const EXIT = 8
/** The start may not sit closer to the mass than this. */
const MIN_R = 0.2
/** The slider bounds of the start and of the velocity. */
const START_MAX = 2.4
const SPEED_MAX = 2
const clamp = (v: number, m: number) => Math.min(m, Math.max(-m, v))

const KIND_LABEL = { ellipse: 'ellipse (ℰ < 0)', parabola: 'parabola (ℰ ≈ 0)', hyperbola: 'hyperbola (ℰ > 0)' }

/** The sector swept between run indices i and j: the mass at the origin, then the orbit's points. */
function sector(x: readonly number[], y: readonly number[], i: number, j: number) {
  const sx = [0, ...x.slice(i, j + 1)]
  const sy = [0, ...y.slice(i, j + 1)]
  return { sx, sy, area: Math.abs(polygonArea(sx, sy)) }
}

export function KeplerOrbit() {
  const t = useTokens()
  const { values, set } = useParams({ x0: 1, y0: 0, vx: 0.3, vy: 0.7, show: true as boolean })
  const { x0, y0, vx, vy, show } = values
  const r0: V2 = [x0, y0]
  const el = useMemo(() => elements([x0, y0], [vx, vy]), [x0, y0, vx, vy])
  const orbit = useMemo(() => integrateOrbit([x0, y0], [vx, vy], { rExit: EXIT }), [x0, y0, vx, vy])
  const exact = useMemo(() => conic(el, EXIT), [el])

  const tEnd = orbit.t[orbit.t.length - 1] ?? 0
  const playback = useKeptPlayback(FRAMES + 1)
  const frame = playback.frame
  const tNow = (tEnd * frame) / FRAMES
  const at = upTo(orbit.t, tNow + 1e-12)

  // Equal time slices of the run: alternate ones shaded, each with its swept area.
  const slices = useMemo(() => {
    const out: { shape: Omit<Polygon, 'colour'>; area: number }[] = []
    for (let k = 0; k < SLICES; k++) {
      const i = upTo(orbit.t, (tEnd * k) / SLICES + 1e-12)
      const j = upTo(orbit.t, (tEnd * (k + 1)) / SLICES + 1e-12)
      if (j <= i) continue
      const { sx, sy, area } = sector(orbit.x, orbit.y, i, j)
      out.push({
        shape: {
          name: 'equal times',
          points: sx.map((v, n) => [v, sy[n]] as const),
          opacity: k % 2 ? 0.08 : 0.28,
          edges: false,
        },
        area,
      })
    }
    return out
  }, [orbit, tEnd])
  const areas = slices.map((s) => s.area)
  const areaSpread = areas.length ? (Math.max(...areas) - Math.min(...areas)) / Math.max(...areas) : NaN
  const maxEnergyError = orbit.energyError.reduce((m, v) => Math.max(m, Math.abs(v)), 0)

  const moveStart = ([px, py]: readonly [number, number]) => {
    const r = Math.hypot(px, py)
    if (r < 1e-9) {
      set({ x0: MIN_R, y0: 0 })
      return
    }
    const s = r < MIN_R ? MIN_R / r : 1
    set({ x0: clamp(px * s, START_MAX), y0: clamp(py * s, START_MAX) })
  }
  const moveTip = ([px, py]: readonly [number, number]) => {
    set({ vx: clamp(px - x0, SPEED_MAX), vy: clamp(py - y0, SPEED_MAX) })
  }
  const body: V2 = [orbit.x[at] ?? x0, orbit.y[at] ?? y0]
  const tip: V2 = [x0 + vx, y0 + vy]
  const speed = Math.hypot(vx, vy)
  const r = Math.hypot(x0, y0)

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          ...(show && slices.length > 0 ? [polygons(slices.map((s) => ({ ...s.shape, colour: t.tab1 })))] : []),
          lines([
            { name: 'conic (closed form)', x: exact.x, y: exact.y, colour: t.muted, dash: 'dashed' },
            { name: 'orbit (velocity Verlet)', x: orbit.x, y: orbit.y, colour: t.tab0 },
            { name: 'radius', x: [0, body[0]], y: [0, body[1]], colour: t.muted, width: 1 },
          ]),
          points([
            { name: 'mass', x: [0], y: [0], colour: t.fg, size: 12 },
            { name: 'body', x: [body[0]], y: [body[1]], colour: t.tab0, size: 9 },
          ]),
          vectorField([{ from: r0, to: tip, magnitude: 1 }], { colour: t.tab2, head: 10, width: 2 }),
          points([
            { x: [tip[0]], y: [tip[1]], labels: ['v₀'], symbol: 'none', labelOffset: [8, -10], labelColour: t.tab2 },
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: 'x', limits: [-VIEW, VIEW] },
          y: { label: 'y', limits: [-VIEW, VIEW] },
        },
      ),
    [show, slices, exact, orbit, body[0], body[1], r0[0], r0[1], tip[0], tip[1], t],
  )

  return (
    <FigureFrame
      title="Orbits from one start"
      width="fill"
      height="auto"
      playback={playback}
      controls={
        <div className="flex w-full flex-col gap-3">
          <Toggle label="shade equal times" value={show} onChange={(v) => set({ show: v })} />
          <div className="flex flex-col gap-1">
            <span className="text-xs text-muted-foreground">time t</span>
            <Player controller={playback} stamp={(i) => `t = ${((tEnd * i) / FRAMES).toFixed(2)}`} />
          </div>
        </div>
      }
      caption="One body under the attraction of a unit mass at the origin (G M = 1). Drag the start point, and drag the arrow's tip to set the initial velocity. The solid curve is the orbit integrated by velocity Verlet for one period (an ellipse) or until it leaves the view (a parabola or hyperbola); the dashed curve is the conic p/(1 + e cos ν) from the readouts. Speeds below the escape speed √(2/r₀) close the orbit; speeds above it open it. The shaded wedges cover equal times, and their areas agree, which is Kepler's second law. Play to move the body along the orbit. Starts aimed almost at the mass pass so close to it that the fixed-step integrator fails, and the energy error readout shows it."
    >
      <div className="flex flex-col gap-3">
        <div className="mx-auto w-full max-w-xl">
          <ResponsiveChart
            square
            build={build}
            overlay={
              <>
                <DraggablePoints
                  points={[r0]}
                  constrain={inBox([-START_MAX, START_MAX], [-START_MAX, START_MAX])}
                  onChange={(pts) => pts[0] && moveStart(pts[0])}
                  colour={t.fg}
                  labels={['start']}
                />
                <DraggablePoints
                  points={[tip]}
                  onChange={(pts) => pts[0] && moveTip(pts[0])}
                  colour={t.tab2}
                  labels={['velocity']}
                />
              </>
            }
          />
        </div>
        <ReadoutGroups
          groups={[
            {
              title: 'conserved quantities',
              items: [
                { label: 'energy ℰ = v²/2 − 1/r', value: fmt(el.energy) },
                { label: 'angular momentum h', value: fmt(el.angularMomentum) },
                { label: 'eccentricity e', value: fmt(el.eccentricity) },
                { label: 'orbit', value: KIND_LABEL[el.kind] },
              ],
            },
            {
              title: 'the orbit',
              items: [
                { label: 'semi-major axis a', value: el.energy < 0 ? fmt(el.semiMajorAxis) : '–' },
                { label: 'period T = 2π√(a³)', value: fmt(el.period) },
                { label: 'pericentre r_p', value: fmt(el.pericentre) },
                {
                  label: 'speed |v₀| (circular 1/√r₀, escape √(2/r₀))',
                  value: `${fmt(speed)} (${fmt(1 / Math.sqrt(r))}, ${fmt(Math.sqrt(2 / r))})`,
                },
              ],
            },
            {
              title: 'integration',
              items: [
                { label: 'velocity Verlet steps (step size)', value: `${orbit.steps} (${fmt(orbit.stepSize)})` },
                { label: 'largest energy error', value: fmt(maxEnergyError) },
                { label: 'slice areas: spread / largest', value: fmt(areaSpread) },
              ],
            },
          ]}
        />
      </div>
    </FigureFrame>
  )
}
