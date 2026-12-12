import { useCallback, useMemo, useState } from 'react'
import { RK4, rkStep } from 'omai-engine/dynamics/ode'
import { fromStorage, toFlat, type Value } from 'omai-engine/tensor'
import { cartesian, lines, points, type Curve, type Layer } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  chain,
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  onGrid,
  Player,
  ResponsiveChart,
  Select,
  Toggle,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { ReadoutGroups, useKeptPlayback, useSettled } from '../_shared/figure'
import { invariants, kirchhoff, tracerGrid, type Vortex } from './vortices'

type Box = { x: [number, number]; y: [number, number] }

/** A starting arrangement: its vortices, the view, how long to run, and whether to follow the vortices. */
type Setup = { label: string; vortices: Vortex[]; box: Box; duration: number; follow: boolean }

const BOX: Box = { x: [-4, 4], y: [-3, 3] }

type SetupKey = 'pair' | 'like' | 'leapfrog' | 'three' | 'four'

const SETUPS: Record<SetupKey, Setup> = {
  pair: {
    label: 'opposite pair',
    vortices: [
      { x: -2.5, y: 0.5, kappa: 1 },
      { x: -2.5, y: -0.5, kappa: -1 },
    ],
    box: BOX,
    duration: 6,
    follow: false,
  },
  like: {
    label: 'like pair',
    vortices: [
      { x: -0.5, y: 0, kappa: 1 },
      { x: 0.5, y: 0, kappa: 1 },
    ],
    box: BOX,
    duration: 2 * Math.PI,
    follow: false,
  },
  leapfrog: {
    label: 'two pairs leapfrog',
    vortices: [
      { x: 0, y: 1, kappa: 1 },
      { x: 0, y: -1, kappa: -1 },
      { x: 0, y: 0.5, kappa: 1 },
      { x: 0, y: -0.5, kappa: -1 },
    ],
    box: BOX,
    duration: 18,
    follow: true,
  },
  three: {
    label: 'three vortices',
    vortices: [
      { x: -1, y: -0.4, kappa: 1 },
      { x: 1, y: -0.6, kappa: 1 },
      { x: 0.2, y: 1, kappa: 1 },
    ],
    box: BOX,
    duration: 30,
    follow: false,
  },
  four: {
    label: 'four vortices',
    vortices: [
      { x: -1, y: -0.4, kappa: 1 },
      { x: 1, y: -0.6, kappa: 1 },
      { x: 0.2, y: 1, kappa: 1 },
      { x: 0.6, y: 0.2, kappa: 1 },
    ],
    box: BOX,
    duration: 30,
    follow: false,
  },
}

const SUBSCRIPT = ['₁', '₂', '₃', '₄']

const SETUP_OPTIONS = (Object.keys(SETUPS) as SetupKey[]).map((k) => ({ value: k, label: SETUPS[k].label }))

/** What each start remembers of its own settings: its vortices (start and strength), duration and frame. */
type Case = { vortices: Vortex[]; duration: number; follow: boolean }

const caseOf = (s: Setup): Case => ({
  vortices: s.vortices.map((v) => ({ ...v })),
  duration: Math.round(s.duration * 100) / 100,
  follow: s.follow,
})

const INITIAL_CASES = Object.fromEntries(
  (Object.keys(SETUPS) as SetupKey[]).map((k) => [k, caseOf(SETUPS[k])]),
) as Record<SetupKey, Case>

/** Frames kept for the player. */
const FRAMES = 300
/** Tracers per unit length on the grid seeded over the view (none right beside a vortex), and their largest number. */
const TRACER_DENSITY = 3.6
const MAX_TRACERS = 2500
/** The tracers' smoothing length: within it of a vortex a tracer feels a smoothed velocity. */
const TRACER_CORE = 0.05
/** The twin run starts with vortex 1 moved this far in x. */
const TWIN_NUDGE = 1e-6

type Run = { frames: number[][]; times: number[] }

/** Integrates the state from z0 with RK4 and keeps about FRAMES frames (every `every`-th step and the last). */
function integrate(kappa: number[], z0: number[], duration: number, dt: number): Run {
  const steps = Math.max(1, Math.round(duration / dt))
  const every = Math.max(1, Math.round(steps / FRAMES))
  const f = kirchhoff(kappa, TRACER_CORE)
  let z: Value = fromStorage(Float64Array.from(z0), [z0.length], 'float64')
  let time = 0
  const run: Run = { frames: [[...z0]], times: [0] }
  for (let k = 1; k <= steps; k++) {
    z = rkStep(f, time, z, dt, RK4)
    time += dt
    if (k % every === 0 || k === steps) {
      run.frames.push(toFlat(z))
      run.times.push(time)
    }
  }
  return run
}

const fmt = (v: number) => formatNumber(v)

/** Point vortices moving under Kirchhoff's equations, with passive tracers and a twin run for sensitivity. */
export function PointVortices() {
  const tk = useTokens()
  const { values, set } = useParams({ setup: 'pair' as SetupKey, dt: 0.01, tracers: true as boolean })
  const [cases, setCases] = useState(INITIAL_CASES)
  const key = values.setup
  const setup = SETUPS[key]
  const { vortices, duration, follow } = cases[key]
  const setCase = useCallback(
    (patch: Partial<Case>) => setCases((c) => ({ ...c, [key]: { ...c[key], ...patch } })),
    [key],
  )
  const n = vortices.length
  const { dt } = values
  const kappa = useMemo(() => vortices.map((v) => v.kappa), [vortices])
  const z0 = useMemo(() => vortices.flatMap((v) => [v.x, v.y]), [vortices])

  // The vortices alone (cheap: recomputed on every drag) and a twin nudged by 10⁻⁶.
  const main = useMemo(() => integrate(kappa, z0, duration, dt), [kappa, z0, duration, dt])
  const twin = useMemo(() => {
    const nudged = [...z0]
    nudged[0] += TWIN_NUDGE
    return integrate(kappa, nudged, duration, dt)
  }, [kappa, z0, duration, dt])

  // The tracers, seeded over the view (stretched ahead of the vortices when following them), run once the drag ends.
  const tracerInputs = useMemo(
    () => ({ on: values.tracers, setup, follow, main, n, z0, vortices, kappa, duration, dt }),
    [values.tracers, setup, follow, main, n, z0, vortices, kappa, duration, dt],
  )
  const settled = useSettled(tracerInputs)
  const tracersStale = settled !== tracerInputs
  const tracerRun = useMemo(() => {
    const s = settled
    if (!s.on) return null
    const box: Box = { x: [...s.setup.box.x], y: [...s.setup.box.y] }
    if (s.follow) {
      const last = s.main.frames[s.main.frames.length - 1]
      let dx = 0
      let dy = 0
      for (let i = 0; i < s.n; i++) {
        dx += (last[2 * i] - s.z0[2 * i]) / s.n
        dy += (last[2 * i + 1] - s.z0[2 * i + 1]) / s.n
      }
      box.x = [box.x[0] + Math.min(0, dx), box.x[1] + Math.max(0, dx)]
      box.y = [box.y[0] + Math.min(0, dy), box.y[1] + Math.max(0, dy)]
    }
    const width = box.x[1] - box.x[0]
    const height = box.y[1] - box.y[0]
    const density = Math.min(TRACER_DENSITY, Math.sqrt(MAX_TRACERS / (width * height)))
    const grid = tracerGrid(box, Math.ceil(width * density), Math.ceil(height * density), s.vortices, 0.15)
    return { n: s.n, run: integrate(s.kappa, [...s.z0, ...grid], s.duration, s.dt) }
  }, [settled])

  const count = main.frames.length
  const playback = useKeptPlayback(count)
  const at = Math.min(playback.frame, count - 1)

  // The displayed frame: the lab frame, or one moving with the mean vortex position (equal to the lab frame at t = 0).
  const offsets = useMemo(
    () =>
      main.frames.map((z) => {
        if (!follow) return [0, 0]
        let ox = 0
        let oy = 0
        for (let i = 0; i < n; i++) {
          ox += (z[2 * i] - z0[2 * i]) / n
          oy += (z[2 * i + 1] - z0[2 * i + 1]) / n
        }
        return [ox, oy]
      }),
    [main, follow, n, z0],
  )

  const paths = useMemo(
    () =>
      vortices.map((_, i) => ({
        x: main.frames.map((z, f) => z[2 * i] - offsets[f][0]),
        y: main.frames.map((z, f) => z[2 * i + 1] - offsets[f][1]),
      })),
    [vortices, main, offsets],
  )

  const z = main.frames[at]
  const [ox, oy] = offsets[at]
  const now = {
    x: vortices.map((_, i) => z[2 * i] - ox),
    y: vortices.map((_, i) => z[2 * i + 1] - oy),
  }
  const tracers = useMemo(() => {
    if (!tracerRun) return null
    const run = tracerRun.run
    const f = Math.min(at, run.frames.length - 1)
    const w = run.frames[f]
    const xs: number[] = []
    const ys: number[] = []
    for (let k = 2 * tracerRun.n; k < w.length; k += 2) {
      xs.push(w[k] - ox)
      ys.push(w[k + 1] - oy)
    }
    return xs.length > 0 ? { x: xs, y: ys } : null
  }, [tracerRun, at, ox, oy])

  const start = invariants(main.frames[0], kappa)
  const current = invariants(z, kappa)
  const zt = twin.frames[Math.min(at, twin.frames.length - 1)]
  let separation = 0
  for (let k = 0; k < 2 * n; k++) separation += (z[k] - zt[k]) ** 2
  separation = Math.sqrt(separation)

  const build = useCallback(
    (fig: Figure) => {
      const layers: Layer[] = []
      if (values.tracers && tracers) {
        layers.push(
          points([
            {
              name: 'tracers',
              x: tracers.x,
              y: tracers.y,
              colour: tk.muted,
              size: 3,
              opacity: tracersStale ? 0.3 : 0.8,
            },
          ]),
        )
      }
      const pathCurves: Curve[] = paths.map((p, i) => ({
        name: vortices[i].kappa >= 0 ? 'path, Γ > 0' : 'path, Γ < 0',
        x: p.x.slice(0, at + 1),
        y: p.y.slice(0, at + 1),
        colour: vortices[i].kappa >= 0 ? tk.tab0 : tk.tab1,
        width: 1.5,
      }))
      layers.push(lines(pathCurves))
      const up = vortices.map((_, i) => i).filter((i) => vortices[i].kappa >= 0)
      const down = vortices.map((_, i) => i).filter((i) => vortices[i].kappa < 0)
      const sets = [
        { idx: up, name: 'Γ > 0 (counter-clockwise)', colour: tk.tab0 },
        { idx: down, name: 'Γ < 0 (clockwise)', colour: tk.tab1 },
      ].filter((s) => s.idx.length > 0)
      layers.push(
        points(
          sets.map((s) => ({
            name: s.name,
            x: s.idx.map((i) => now.x[i]),
            y: s.idx.map((i) => now.y[i]),
            colour: s.colour,
            size: 10,
          })),
        ),
      )
      // The numbers of the start handles.
      layers.push(
        points([
          {
            x: vortices.map((v) => v.x),
            y: vortices.map((v) => v.y),
            labels: vortices.map((_, i) => String(i + 1)),
            symbol: 'none',
            labelOffset: [8, -10],
            labelColour: tk.fg,
          },
        ]),
      )
      return cartesian(layers, {
        figure: fig,
        aspect: 'equal',
        x: { label: follow ? 'x − x̄(t) + x̄(0)' : 'x', limits: setup.box.x },
        y: { label: 'y', limits: setup.box.y },
      })
    },
    [values.tracers, tracers, tracersStale, paths, vortices, at, now.x, now.y, follow, setup, tk],
  )

  const starts = vortices.map((v) => [v.x, v.y] as const)

  return (
    <FigureFrame
      title="Point vortices"
      width="fill"
      height="auto"
      playback={playback}
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-col gap-1">
            <span className="text-xs text-muted-foreground">1 · vortices</span>
            <div className="flex flex-wrap items-end gap-3">
              <Select label="start" value={key} options={SETUP_OPTIONS} onChange={(v) => set({ setup: v })} />
              {vortices.map((v, i) => (
                <NumberField
                  key={`${key}-k${i}`}
                  label={`Γ${SUBSCRIPT[i]}/2π`}
                  value={v.kappa}
                  onChange={(k) => setCase({ vortices: vortices.map((w, j) => (j === i ? { ...w, kappa: k } : w)) })}
                  min={-2}
                  max={2}
                  step={0.05}
                />
              ))}
              <NumberField
                label="duration t"
                value={duration}
                onChange={(d) => setCase({ duration: d })}
                min={0.01}
                max={200}
                ladder={[2 * Math.PI, 10, 20, 36, 60]}
                slider={false}
              />
              <Toggle label="follow the vortices" value={follow} onChange={(f) => setCase({ follow: f })} />
            </div>
          </div>
          <div className="flex flex-wrap items-end gap-3">
            <NumberField
              label="2 · RK4 step Δt"
              value={dt}
              onChange={(v) => set({ dt: v })}
              min={0.0005}
              max={0.1}
              ladder={[0.002, 0.005, 0.01, 0.02, 0.05]}
              slider={false}
            />
            <Toggle label="tracers" value={values.tracers} onChange={(v) => set({ tracers: v })} />
          </div>
          <div className="flex flex-col gap-1">
            <span className="text-xs text-muted-foreground">time</span>
            <Player controller={playback} stamp={(v) => `t = ${formatNumber(main.times[Math.min(v, count - 1)])}`} />
          </div>
        </div>
      }
      caption="Drag the numbered handles to move each vortex's starting point, and set each strength Γ/2π with its slider (positive turns counter-clockwise). Play the time. An opposite pair translates; a like pair rotates about its centre of vorticity; two coaxial pairs leapfrog; three vortices move regularly while the tracers between them mix; four vortices move chaotically. The twin run starts with vortex 1 moved by 10⁻⁶: its separation grows about linearly in time for two or three vortices and exponentially for four. Grey dots are passive tracers carried by the flow, recomputed when a drag ends. H, (Q, P) and I stay at their starting values up to the integration error."
    >
      <div className="flex flex-col gap-3">
        <ResponsiveChart
          aspect={4 / 3}
          build={build}
          overlay={
            <DraggablePoints
              points={starts}
              constrain={chain(onGrid(0.05), inBox(setup.box.x, setup.box.y))}
              onChange={(pts) =>
                setCase({ vortices: vortices.map((v, i) => ({ ...v, x: pts[i]?.[0] ?? v.x, y: pts[i]?.[1] ?? v.y })) })
              }
              colour={tk.fg}
              labels={vortices.map((_, i) => `vortex ${i + 1}`)}
            />
          }
        />
        <ReadoutGroups
          groups={[
            {
              title: 'now',
              items: [
                { label: 't', value: fmt(main.times[at]) },
                { label: 'twin separation', value: separation.toExponential(1) },
              ],
            },
            {
              title: 'conserved',
              items: [
                { label: 'H/2π', value: `${fmt(current.energy)} (start ${fmt(start.energy)})` },
                { label: 'impulse (Q, P)/2π', value: `(${fmt(current.qx)}, ${fmt(current.py)})` },
                { label: 'angular impulse I/2π', value: `${fmt(current.angular)} (start ${fmt(start.angular)})` },
              ],
            },
          ]}
        />
      </div>
    </FigureFrame>
  )
}
