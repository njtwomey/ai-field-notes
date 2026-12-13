import {
  advection1dAlgorithm,
  btcs,
  courantNumber,
  crankNicolsonScheme,
  dirichlet,
  ftcs,
  grid1d,
  heat1dAlgorithm,
  laxFriedrichsScheme,
  laxWendroffScheme,
  upwindScheme,
  vonNeumann,
  wave1dAlgorithm,
  type AdvectionScheme,
  type HeatScheme,
  type TimeStepState,
  type TwoLevelScheme,
} from 'omai-engine/dynamics/pde'
import { iterate } from 'omai-engine/trace'
import type { Algorithm } from 'omai-engine/trace'
import { useCallback, useEffect, useMemo, useState } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  ControlPanel,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  useParams,
  usePlayback,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'

const fmt = (v: number) => formatNumber(v)

/** One kept step of a PDE run: the time, the field and, for leapfrog, the field one step back. */
type Snapshot = { t: number; u: number[]; prev: number[] | null }

/** Run an omai-engine PDE algorithm for `steps` steps, keeping the start, every `every`-th step and the last one. */
function snapshots<P extends string>(alg: Algorithm<TimeStepState, P>, steps: number, every: number): Snapshot[] {
  const out: Snapshot[] = []
  let last: Snapshot | null = null
  for (const { state, t } of iterate(alg, { maxSteps: steps })) {
    const snap = { t: state.t, u: Array.from(state.u), prev: state.prev === undefined ? null : Array.from(state.prev) }
    if (t % every === 0) out.push(snap)
    last = snap
    if (state.failed) break
  }
  if (last !== null && out[out.length - 1] !== last) out.push(last)
  return out
}

// ---------------------------------------------------------------------------------------------------------------------
// The heat equation and its stability limit.

const HEAT_GRID = grid1d(0, 1, 41)
const HEAT_X = Array.from(HEAT_GRID.x)
const STEP = (x: number) => (x > 0.3 && x < 0.6 ? 1 : 0)
const SCHEMES: { value: HeatScheme; label: string }[] = [
  { value: 'explicit', label: 'explicit (FTCS)' },
  { value: 'implicit', label: 'implicit Euler (BTCS)' },
  { value: 'crank-nicolson', label: 'Crank–Nicolson' },
]
const HEAT_ANALYSIS: Record<string, (r: number) => TwoLevelScheme> = {
  explicit: ftcs,
  implicit: btcs,
  'crank-nicolson': crankNicolsonScheme,
}
const HEAT_T = 0.1
const HEAT_U0 = HEAT_X.map(STEP)

export function HeatSpecimen() {
  const t = useTokens()
  const { values, set } = useParams({ scheme: 'explicit' as HeatScheme, r: 0.45 })
  const { scheme, r } = values
  const dx = HEAT_GRID.dx
  const dt = r * dx * dx
  const steps = Math.max(1, Math.round(HEAT_T / dt))
  const frames = useMemo(
    () =>
      snapshots(
        heat1dAlgorithm(STEP, HEAT_GRID, {
          alpha: 1,
          left: dirichlet(0),
          right: dirichlet(0),
          dt,
          tEnd: steps * dt,
          scheme,
        }),
        steps,
        Math.max(1, Math.floor(steps / 100)),
      ),
    [dt, scheme, steps],
  )
  const report = useMemo(() => vonNeumann((HEAT_ANALYSIS[scheme] ?? ftcs)(r)), [scheme, r])
  const playback = usePlayback(frames.length, { fps: 30 })
  const at = Math.min(playback.frame, frames.length - 1)
  const now = frames[at]
  const u = now?.u ?? HEAT_U0
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'u(x, 0)', x: HEAT_X, y: HEAT_U0, colour: t.muted, dash: 'dashed' },
            { name: 'u(x, t)', x: HEAT_X, y: u, colour: t.tab0 },
          ]),
        ],
        { figure: fig, x: { label: 'x', limits: [0, 1] }, y: { label: 'u', limits: [-0.5, 1.5] } },
      ),
    [u, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The heat equation and its stability limit"
      purpose="Explicit time stepping of u_t = u_xx is stable only while r = DΔt/Δx² ≤ ½; past it the finest grid oscillation grows by |1 − 4r| per step. The implicit schemes are stable at any r."
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · scheme" columns={2}>
            <Select label="time stepping" value={scheme} options={SCHEMES} onChange={(v) => set({ scheme: v })} />
            <NumberField
              label="r = DΔt/Δx²"
              value={r}
              onChange={(v) => set({ r: v })}
              min={0.05}
              max={1.5}
              step={0.01}
            />
          </ControlPanel>
          <ControlPanel title="2 · time">
            <Player controller={playback} stamp={(i) => `t = ${fmt(frames[i]?.t ?? 0)}`} />
          </ControlPanel>
        </div>
      }
      playback={playback}
      readouts={[
        { label: 'r', value: fmt(r) },
        { label: 'largest growth factor |G|', value: fmt(report.maxGrowth) },
        { label: 'von Neumann stable', value: report.stable ? 'yes' : 'no' },
        { label: 'steps so far', value: String(Math.round((now?.t ?? 0) / dt)) },
        { label: 'max |u|', value: fmt(Math.max(...u.map(Math.abs))) },
      ]}
      caption="A unit step on [0.3, 0.6] with u = 0 at both ends, on 41 points, by omai-engine's heat1dAlgorithm; the growth factor comes from vonNeumann on the matching ftcs, btcs or crankNicolsonScheme. Play to watch it diffuse up to t = 0.1. With the explicit scheme, move r past 0.5: the solution breaks into a sawtooth that grows without bound. Crank–Nicolson stays bounded but, at large r, lets the sharp edges ring for a while; implicit Euler smooths them at once."
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.3} build={build} />
    </FigureFrame>
  )
}

// ---------------------------------------------------------------------------------------------------------------------
// Transport schemes after whole periods.

const T_GRID = grid1d(0, 1, 101)
const T_X = Array.from(T_GRID.x)
const PROFILE = (x: number) => (x > 0.1 && x < 0.3 ? 1 : 0) + Math.exp(-200 * (x - 0.65) ** 2)
const TRANSPORT: { value: AdvectionScheme; label: string; slot: number; analysis: (nu: number) => TwoLevelScheme }[] = [
  { value: 'upwind', label: 'upwind', slot: 0, analysis: upwindScheme },
  { value: 'lax-friedrichs', label: 'Lax–Friedrichs', slot: 1, analysis: laxFriedrichsScheme },
  { value: 'lax-wendroff', label: 'Lax–Wendroff', slot: 2, analysis: laxWendroffScheme },
]

/** The exact solution of u_t + u_x = 0 on the periodic unit interval: the profile shifted by t. */
const shifted = (time: number) => T_X.map((x) => PROFILE((((x - time) % 1) + 1) % 1))

export function TransportSchemesSpecimen() {
  const t = useTokens()
  const { values, set } = useParams({ nu: 0.8, periods: 1 })
  const { nu, periods } = values
  const runs = useMemo(() => {
    const dt = nu * T_GRID.dx
    const steps = Math.round(periods / dt)
    // About 60 frames per period, at most 300.
    const every = Math.max(1, Math.round(steps / Math.min(300, 60 * periods)))
    return TRANSPORT.map((m) => ({
      ...m,
      frames: snapshots(
        advection1dAlgorithm(PROFILE, T_GRID, { velocity: 1, dt, tEnd: steps * dt, scheme: m.value }),
        steps,
        every,
      ),
    }))
  }, [nu, periods])
  const count = runs[0]?.frames.length ?? 1
  const playback = usePlayback(count, { fps: 30 })
  // The figure compares the schemes after whole periods, where the exact solution is the initial profile again, so the
  // player opens at its last frame (again whenever the run changes length).
  const [opened, setOpened] = useState(-1)
  const { seek } = playback
  useEffect(() => {
    if (opened === count) return
    seek(count - 1)
    setOpened(count)
  }, [count, opened, seek])
  const at = Math.min(playback.frame, count - 1)
  const time = runs[0]?.frames[at]?.t ?? 0
  const exact = useMemo(() => shifted(time), [time])
  const growth = useMemo(() => runs.map((m) => vonNeumann(m.analysis(nu)).maxGrowth), [runs, nu])
  const colours = [t.tab0, t.tab1, t.tab2]
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'exact (the profile shifted by t)', x: T_X, y: exact, colour: t.muted, dash: 'dashed' },
            ...runs.map((m) => ({
              name: m.label,
              x: T_X,
              y: m.frames[Math.min(at, m.frames.length - 1)]?.u ?? [],
              colour: colours[m.slot] ?? t.fg,
            })),
          ]),
        ],
        { figure: fig, x: { label: 'x', limits: [0, 1] }, y: { label: 'u', limits: [-0.5, 1.5] } },
      ),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [runs, at, exact, t],
  )
  const courant = courantNumber(1, nu * T_GRID.dx, T_GRID.dx)
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Transport schemes after whole periods"
      purpose="On u_t + u_x = 0 the exact solution returns to its start after each period; upwind and Lax–Friedrichs smear it (numerical diffusion), Lax–Wendroff keeps the bump but rings behind the square edges (dispersion)."
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · discretisation" columns={2}>
            <NumberField
              label="Courant number ν = cΔt/Δx"
              value={nu}
              onChange={(v) => set({ nu: v })}
              min={0.1}
              max={1.2}
              step={0.05}
            />
            <NumberField
              label="periods"
              value={periods}
              onChange={(v) => set({ periods: v })}
              min={1}
              max={5}
              step={1}
              integer
            />
          </ControlPanel>
          <ControlPanel title="2 · time">
            <Player controller={playback} stamp={(i) => `t = ${fmt(runs[0]?.frames[i]?.t ?? 0)}`} />
          </ControlPanel>
        </div>
      }
      playback={playback}
      readouts={[
        { label: 'ν (courantNumber)', value: fmt(courant) },
        { label: 'CFL condition ν ≤ 1', value: courant <= 1 + 1e-12 ? 'holds' : 'violated' },
        ...runs.map((m, i) => ({ label: `${m.label}: largest |G|`, value: fmt(growth[i] ?? NaN) })),
        { label: 't', value: fmt(time) },
      ]}
      caption="A square pulse and a Gaussian bump on a periodic grid of 100 cells, moving right at speed 1, by omai-engine's advection1dAlgorithm; the growth factors come from vonNeumann on upwindScheme, laxFriedrichsScheme and laxWendroffScheme. Play to watch the schemes carry it round; the figure opens at the end, after whole periods, where the exact solution is the initial profile again. At ν = 1 upwind and Lax–Wendroff shift exactly one cell per step and are exact; past 1 every scheme blows up."
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.3} build={build} />
    </FigureFrame>
  )
}

// ---------------------------------------------------------------------------------------------------------------------
// The wave equation.

const W_GRID = grid1d(0, 1, 101)
const W_X = Array.from(W_GRID.x)
const PLUCK = (x: number) => Math.exp(-300 * (x - 0.3) ** 2)
const W_T = 2
const W_U0 = W_X.map(PLUCK)

/**
 * The discrete energy leapfrog conserves exactly for ν ≤ 1: the kinetic term from the time difference and the
 * potential term from the product of the space differences at the two time levels.
 */
function leapfrogEnergy(u: readonly number[], prev: readonly number[], dt: number, dx: number): number {
  let kinetic = 0
  let potential = 0
  for (let i = 0; i < u.length; i++) {
    const v = ((u[i] ?? 0) - (prev[i] ?? 0)) / dt
    kinetic += v * v
    if (i + 1 < u.length)
      potential += (((u[i + 1] ?? 0) - (u[i] ?? 0)) * ((prev[i + 1] ?? 0) - (prev[i] ?? 0))) / (dx * dx)
  }
  return 0.5 * dx * (kinetic + potential)
}

export function WaveSpecimen() {
  const t = useTokens()
  const { values, set } = useParams({ nu: 0.9 })
  const { nu } = values
  const dt = nu * W_GRID.dx
  const steps = Math.round(W_T / dt)
  const run = useMemo(() => {
    const frames = snapshots(
      wave1dAlgorithm(PLUCK, () => 0, W_GRID, { c: 1, dt, tEnd: steps * dt, left: dirichlet(0), right: dirichlet(0) }),
      steps,
      Math.max(1, Math.round(steps / 200)),
    )
    const energy = frames.map((f) => (f.prev === null ? NaN : leapfrogEnergy(f.u, f.prev, dt, W_GRID.dx)))
    const e0 = energy.find(Number.isFinite) ?? 1
    const drift = energy.map((v) => (v - e0) / e0)
    const finite = drift.filter(Number.isFinite).map(Math.abs)
    // The drift axis: its largest value over the run, capped so a blow-up does not flatten the stable part.
    const top = Math.min(1, Math.max(1e-6, ...finite)) * 1.1
    return { frames, t: frames.map((f) => f.t), drift, top }
  }, [dt, steps])
  const playback = usePlayback(run.frames.length, { fps: 30 })
  const at = Math.min(playback.frame, run.frames.length - 1)
  const now = run.frames[at]
  const courant = courantNumber(1, dt, W_GRID.dx)
  const buildU = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'u(x, 0)', x: W_X, y: W_U0, colour: t.muted, dash: 'dashed' },
            { name: 'u(x, t)', x: W_X, y: now?.u ?? W_U0, colour: t.tab0 },
          ]),
        ],
        { figure: fig, x: { label: 'x', limits: [0, 1] }, y: { label: 'u', limits: [-1.1, 1.1] } },
      ),
    [now, t],
  )
  const buildE = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'relative energy drift', x: run.t.slice(0, at + 1), y: run.drift.slice(0, at + 1), colour: t.tab1 },
          ]),
          points([{ name: 'now', x: [now?.t ?? 0], y: [run.drift[at] ?? NaN], colour: t.fg, size: 8 }]),
        ],
        {
          figure: fig,
          x: { label: 't', limits: [0, W_T] },
          y: { label: '(E − E₀)/E₀', limits: [-run.top, run.top] },
          legend: false,
        },
      ),
    [run, at, now, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The wave equation by leapfrog"
      purpose="A plucked string splits into two pulses moving at speed c and reflecting, inverted, from the fixed ends; leapfrog conserves the discrete energy while ν ≤ 1."
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · discretisation">
            <NumberField
              label="Courant number ν"
              value={nu}
              onChange={(v) => set({ nu: v })}
              min={0.2}
              max={1.05}
              step={0.01}
            />
          </ControlPanel>
          <ControlPanel title="2 · time">
            <Player controller={playback} stamp={(i) => `t = ${fmt(run.frames[i]?.t ?? 0)}`} />
          </ControlPanel>
        </div>
      }
      playback={playback}
      readouts={[
        { label: 'ν (courantNumber)', value: fmt(courant) },
        { label: 'CFL condition ν ≤ 1', value: courant <= 1 + 1e-12 ? 'holds' : 'violated' },
        { label: 'energy drift at t', value: fmt(run.drift[at] ?? NaN) },
      ]}
      caption="u(x, 0) a narrow bump at x = 0.3, at rest, fixed ends, by omai-engine's wave1dAlgorithm (leapfrog). Play to watch the two pulses travel, reflect and cross; below, the relative change of leapfrog's discrete energy ½Σ(Δₜu)² + ½c²Σ Δₓuⁿ Δₓuⁿ⁻¹ up to t (computed in the figure from the two time levels the engine's state carries). The pulses keep their shape best at ν = 1 (exact on the grid); smaller ν adds a dispersive wake; ν just above 1 blows up after a few crossings."
    >
      <div className="flex w-full flex-col gap-2">
        <ResponsiveChart aspect={720 / 260} narrowAspect={1.3} build={buildU} />
        <ResponsiveChart aspect={720 / 180} narrowAspect={2} build={buildE} />
      </div>
    </FigureFrame>
  )
}
