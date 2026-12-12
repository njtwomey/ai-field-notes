import { useCallback, useEffect, useMemo } from 'react'
import { cartesian, lines, points, vectorField } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  Select,
  useParams,
  usePlayback,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { ReadoutGroups } from '../_shared/figure'
import { epicycle, epicyclicFrequency, SHEAR_EXPONENT, type Potential } from './shear'

/** The kick arrow is drawn this many times its length in velocity units. */
const ARROW = 2
const KICK = 0.3
/** Kept steps per player position. */
const STRIDE = 3

const clamp = (v: number) => Math.min(KICK, Math.max(-KICK, Math.round(v / 0.01) * 0.01))
const circle = Array.from({ length: 181 }, (_, i) => (2 * Math.PI * i) / 180)

const POTENTIALS: { value: Potential; label: string }[] = [
  { value: 'kepler', label: 'point mass, Φ = −1/r (Kepler)' },
  { value: 'flat', label: 'flat rotation curve, Φ = ln r' },
]

/**
 * A particle kicked off a circular orbit at r = 1, in the inertial frame and in the frame rotating with the circular
 * orbit, where it traces an epicycle about a guiding centre. The integration is RK4; Hill's linear solution is drawn
 * beside it.
 */
export function EpicycleKick() {
  const tk = useTokens()
  const { values, set } = useParams({
    potential: 'kepler' as Potential,
    u0: 0.1,
    v0: 0,
    orbits: 3,
    stepsPerOrbit: 400,
  })
  const { potential, u0, v0 } = values
  const q = SHEAR_EXPONENT[potential]
  const kappa = epicyclicFrequency(1, q)

  const r = useMemo(
    () => epicycle(potential, u0, v0, values.orbits, values.stepsPerOrbit),
    [potential, u0, v0, values.orbits, values.stepsPerOrbit],
  )
  const count = Math.floor((r.t.length - 1) / STRIDE) + 1
  // The player restarts at t = 0 whenever the run changes.
  const playback = usePlayback(count, { fps: 60 })
  const { seek } = playback
  useEffect(() => seek(0), [r, seek])
  const k = Math.min(playback.frame, count - 1)
  const i = k * STRIDE
  const upTo = <T,>(a: T[]) => a.slice(0, i + 1)

  const peri = r.pericentres
  const swept = peri.length >= 2 ? ((peri[1].phi - peri[0].phi) * 180) / Math.PI : NaN
  const radialPeriod = peri.length >= 2 ? peri[1].time - peri[0].time : NaN

  const range = useMemo(() => {
    let lo = 0
    let hi = 0
    for (const v of [...r.eta, ...r.hillEta]) {
      lo = Math.min(lo, v)
      hi = Math.max(hi, v)
    }
    let xlo = 0
    let xhi = 0
    for (const v of [...r.xi, ...r.hillXi]) {
      xlo = Math.min(xlo, v)
      xhi = Math.max(xhi, v)
    }
    const pad = 0.1 * Math.max(hi - lo, xhi - xlo, 0.2)
    return { eta: [lo - pad, hi + pad] as [number, number], xi: [xlo - pad, xhi + pad] as [number, number] }
  }, [r])

  const tip: [number, number] = [1 + ARROW * u0, ARROW * v0]
  const buildInertial = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'r = 1', x: circle.map(Math.cos), y: circle.map(Math.sin), colour: tk.muted },
            { name: 'orbit (whole run)', x: r.x, y: r.y, colour: tk.muted, width: 1 },
            { name: 'orbit', x: upTo(r.x), y: upTo(r.y), colour: tk.tab0 },
          ]),
          points([{ name: 'particle', x: [r.x[i]], y: [r.y[i]], colour: tk.fg }]),
          vectorField([{ from: [1, 0], to: tip, magnitude: 1 }], { colour: tk.tab1, head: 10, width: 2 }),
          points([
            { x: [tip[0]], y: [tip[1]], labels: ['kick'], symbol: 'none', labelOffset: [8, -10], labelColour: tk.tab1 },
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: 'x', limits: [-1.7, 1.7] },
          y: { label: 'y', limits: [-1.7, 1.7] },
        },
      ),
    [r, i, tip[0], tip[1], tk],
  )
  const buildRotating = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: "Hill's linear solution", x: r.hillEta, y: r.hillXi, colour: tk.fg, dash: 'dashed', width: 1 },
            { name: 'epicycle (whole run)', x: r.eta, y: r.xi, colour: tk.muted, width: 1 },
            { name: 'epicycle', x: upTo(r.eta), y: upTo(r.xi), colour: tk.tab0 },
          ]),
          points([{ name: 'particle', x: [r.eta[i]], y: [r.xi[i]], colour: tk.fg }]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: 'η, azimuthal offset (behind ← → ahead)', limits: range.eta },
          y: { label: 'ξ = r − 1', limits: range.xi },
        },
      ),
    [r, i, range, tk],
  )

  return (
    <FigureFrame
      title="An epicycle in the rotating frame"
      width="fill"
      height="auto"
      playback={playback}
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap items-end gap-3">
            <Select label="potential" value={potential} options={POTENTIALS} onChange={(v) => set({ potential: v })} />
            <NumberField
              label="orbits"
              value={values.orbits}
              onChange={(v) => set({ orbits: v })}
              min={1}
              max={20}
              integer
              ladder={[1, 3, 10]}
              slider={false}
            />
            <NumberField
              label="RK4 steps per orbit"
              value={values.stepsPerOrbit}
              onChange={(v) => set({ stepsPerOrbit: v })}
              min={20}
              max={4000}
              integer
              ladder={[50, 200, 400, 1000]}
              slider={false}
            />
          </div>
          <div className="flex flex-col gap-1">
            <span className="text-xs text-muted-foreground">time</span>
            <Player
              controller={playback}
              stamp={(p) => `t = ${r.t[Math.min(p * STRIDE, r.t.length - 1)].toFixed(2)}`}
            />
          </div>
        </div>
      }
      caption={
        <>
          Units G = M = 1. The particle starts at (1, 0) with the circular velocity plus a kick of u₀ outwards and v₀
          along the orbit. Drag the arrow tip in the left panel to set the kick (drawn {ARROW} times its length). Left:
          the orbit in the inertial frame, with the circle r = 1. Right: the same motion in the frame rotating with the
          circular orbit, with ξ = r − 1 and η = φ − t (arc length along r = 1), on equal axes; the dashed curve is
          Hill&apos;s linear solution. For a point mass κ = Ω, so the radial oscillation takes exactly one orbit, the
          azimuth swept between pericentres is 360° and the orbit closes into an ellipse. In the rotating frame the
          particle runs backwards round an ellipse twice as long as it is wide. An azimuthal kick moves the guiding
          centre outwards, where the shear carries it backwards. For the flat rotation curve κ = √2 Ω and the orbit does
          not close.
        </>
      }
    >
      <div className="flex flex-col gap-3">
        <div className="grid items-start gap-3 md:grid-cols-[1fr_1.3fr]">
          <ResponsiveChart
            className="min-w-0"
            square
            build={buildInertial}
            overlay={
              <DraggablePoints
                points={[tip]}
                onChange={(pts) => {
                  const p = pts[0]
                  if (p) set({ u0: clamp((p[0] - 1) / ARROW), v0: clamp(p[1] / ARROW) })
                }}
                colour={tk.tab1}
                labels={['kick']}
              />
            }
          />
          <ResponsiveChart className="min-w-0" aspect={1.3} narrowAspect={1.3} build={buildRotating} />
        </div>
        <ReadoutGroups
          groups={[
            {
              title: 'frequencies',
              items: [
                { label: 'κ / Ω, theory', value: formatNumber(kappa) },
                {
                  label: 'κ / Ω, measured as 360° / azimuth swept',
                  value: Number.isFinite(swept) ? formatNumber(360 / swept) : '—',
                },
                {
                  label: 'radial period, between pericentres',
                  value: Number.isFinite(radialPeriod) ? formatNumber(radialPeriod) : '—',
                },
                {
                  label: 'azimuth swept between pericentres',
                  value: Number.isFinite(swept) ? `${swept.toFixed(2)}°` : '—',
                },
              ],
            },
            {
              title: `at t = ${r.t[i].toFixed(2)}`,
              items: [
                { label: 'ξ (radial offset)', value: formatNumber(r.xi[i]) },
                { label: 'η (azimuthal offset)', value: formatNumber(r.eta[i]) },
                { label: 'energy error E − E₀', value: formatNumber(r.energy[i] - r.energy[0]) },
              ],
            },
          ]}
        />
      </div>
    </FigureFrame>
  )
}
