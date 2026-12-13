import { useCallback, useMemo } from 'react'
import { grid1d, heat1dAlgorithm, periodic } from 'omai-engine/dynamics/pde'
import { runAlgorithm } from 'omai-engine/trace'
import { cartesian, lines, type Curve } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  Toggle,
  useParams,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { useKeptPlayback } from '../_shared/figure'
import {
  characteristics,
  initialPhi,
  initialVelocity,
  measureShock,
  velocityFromPhi,
  type ProfileName,
} from './burgers'

const L = 2 * Math.PI
/** Frames kept for the player. */
const FRAMES = 120
/** Grid points across the predicted shock width 8ν/Δu with Δu = 2A, within the grid limits below. */
const POINTS_PER_WIDTH = 12
const MIN_POINTS = 201
const MAX_POINTS = 1601
/** The explicit scheme's diffusion number r = νΔt/Δx²: below ½ it is stable and keeps φ positive. */
const DIFFUSION_NUMBER = 0.4
/** The most grid-point updates (points × time steps) per run, about half a second; a coarser grid keeps within it. */
const WORK = 8e6

const fmt = (v: number) => formatNumber(v)

const PROFILES: { value: ProfileName; label: string }[] = [
  { value: 'sine', label: 'sine, $u_0 = A \\sin x$' },
  { value: 'step', label: 'step, $u_0 = \\pm A$' },
]

/** Burgers' equation solved through the heat equation: φ by the engine's finite differences, mapped back to u. */
export function BurgersShock() {
  const tk = useTokens()
  const { values, set } = useParams({
    profile: 'sine' as ProfileName,
    amp: 1,
    nu: 0.05,
    duration: 3,
    inviscid: true as boolean,
  })
  const { profile, amp, nu, duration } = values

  const run = useMemo(() => {
    const target = Math.ceil(L / ((4 * nu) / amp / POINTS_PER_WIDTH)) + 1
    // Points × steps ≈ n · tν(n − 1)²/(rL²), so the work budget caps n.
    const affordable = Math.floor(Math.cbrt((WORK * DIFFUSION_NUMBER * L * L) / (duration * nu)))
    const n = Math.max(MIN_POINTS, Math.min(MAX_POINTS, target, affordable))
    const dx = L / (n - 1)
    const dt = (DIFFUSION_NUMBER * dx * dx) / nu
    const steps = Math.max(1, Math.ceil(duration / dt))
    const every = Math.max(1, Math.round(steps / FRAMES))
    // FTCS on the periodic grid (the last point repeats the first) for `steps` steps of dt, keeping every `every`-th.
    const heat = heat1dAlgorithm(initialPhi(profile, amp, nu), grid1d(0, L, n), {
      alpha: nu,
      left: periodic(),
      right: periodic(),
      dt,
      tEnd: steps * dt,
      scheme: 'explicit',
      every,
    })
    const { state: done } = runAlgorithm(heat, { maxSteps: steps })
    const xs = Array.from({ length: n }, (_, i) => i * dx)
    const phis = done.us.map((u) => Array.from(u))
    const us = phis.map((p) => velocityFromPhi(p, dx, nu))
    return { n, dx, xs, phis, us, times: [...done.ts] }
  }, [profile, amp, nu, duration])

  const count = run.times.length
  const playback = useKeptPlayback(count)
  const at = Math.min(playback.frame, count - 1)
  const t = run.times[at]
  const u = run.us[at]
  const phi = run.phis[at]
  const phiMax = Math.max(...phi)
  const phiShown = useMemo(() => phi.map((p) => p / phiMax), [phi, phiMax])
  const shock = measureShock(u, run.dx)
  const predicted = (8 * nu) / shock.jump

  const u0 = useMemo(() => initialVelocity(profile, amp), [profile, amp])
  const start = useMemo(() => run.xs.map(u0), [run, u0])
  const chars = useMemo(() => characteristics(u0, t, 600), [u0, t])
  const breaking = profile === 'sine' ? 1 / amp : 0

  const buildU = useCallback(
    (fig: Figure) => {
      const curves: Curve[] = [{ name: '$u$ at $t = 0$', x: run.xs, y: start, colour: tk.muted }]
      if (values.inviscid) {
        curves.push({ name: 'inviscid (characteristics)', x: chars.x, y: chars.u, colour: tk.tab1, dash: 'dashed' })
      }
      curves.push({ name: '$u(x, t)$', x: run.xs, y: Array.from(u), colour: tk.tab0 })
      return cartesian([lines(curves)], {
        figure: fig,
        x: { label: '$x$', limits: [0, L] },
        y: { label: '$u$', limits: [-1.4 * amp, 1.4 * amp] },
      })
    },
    [run, start, chars, u, values.inviscid, amp, tk],
  )
  const buildPhi = useCallback(
    (fig: Figure) =>
      cartesian(
        [lines([{ name: '$\\varphi(x, t) / \\max \\varphi$', x: run.xs, y: Array.from(phiShown), colour: tk.tab2 }])],
        {
          figure: fig,
          x: { label: '$x$', limits: [0, L] },
          y: { label: '$\\varphi / \\max \\varphi$', limits: [0, 1.05] },
        },
      ),
    [run, phiShown, tk],
  )

  return (
    <FigureFrame
      readouts={[
        { label: '$t$', value: fmt(t), group: 'now' },
        {
          label: 'breaking time $1/A$',
          value: profile === 'sine' ? fmt(breaking) : '0 (a jump from the start)',
          group: 'now',
        },
        { label: 'grid', value: `${run.n} points, Δx = ${fmt(run.dx)}`, group: 'now' },
        { label: 'jump $\\Delta u$', value: fmt(shock.jump), group: 'shock' },
        { label: 'measured width $\\Delta u / \\max(-u_x)$', value: fmt(shock.width), group: 'shock' },
        { label: 'predicted width $8\\nu/\\Delta u$', value: fmt(predicted), group: 'shock' },
        { label: 'ratio', value: fmt(shock.width / predicted), group: 'shock' },
        { label: 'grid points across the width', value: fmt(shock.width / run.dx), group: 'shock' },
      ]}
      title="A Burgers shock from the heat equation"
      width="fill"
      height="auto"
      playback={playback}
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap items-end gap-3">
            <Select label="initial profile" value={profile} options={PROFILES} onChange={(v) => set({ profile: v })} />
            <NumberField
              label="amplitude $A$"
              value={amp}
              onChange={(v) => set({ amp: v })}
              min={0.5}
              max={2}
              step={0.05}
            />
            <NumberField
              label="viscosity $\nu$"
              value={nu}
              onChange={(v) => set({ nu: v })}
              min={0.005}
              max={0.5}
              ladder={[0.01, 0.02, 0.05, 0.1, 0.2]}
            />
            <NumberField
              label="duration $t$"
              value={duration}
              onChange={(v) => set({ duration: v })}
              min={0.01}
              max={6}
              ladder={[1, 2, 3, 5]}
            />
            <Toggle label="inviscid characteristics" value={values.inviscid} onChange={(v) => set({ inviscid: v })} />
          </div>
          <div className="flex flex-col gap-1">
            <span className="text-xs text-muted-foreground">time</span>
            <Player controller={playback} stamp={(v) => `$t$ = ${formatNumber(run.times[Math.min(v, count - 1)])}`} />
          </div>
        </div>
      }
      caption="Top: the Burgers velocity $u(x, t)$ on a periodic interval, recovered as $u = -2\nu \varphi_x/\varphi$ from $\varphi$, which the heat equation $\varphi_t = \nu \varphi_{xx}$ evolves (bottom, scaled to a maximum of 1). The engine solves the heat equation by explicit finite differences. Play the time. The sine steepens until it breaks at $t = 1/A$ and then carries a shock at $x = \pi$; the step makes a shock at $x = \pi$ and a rarefaction fan at $x = 0$ from the start. The dashed curve is the inviscid solution by characteristics, which folds over where the viscous solution has its shock. Type a smaller $\nu$: the shock narrows in proportion, and the measured width approaches $8\nu/\Delta u$ once the shock is narrow compared with the wave."
    >
      <div className="flex flex-col gap-3">
        <ResponsiveChart aspect={720 / 280} narrowAspect={1.4} build={buildU} />
        <ResponsiveChart aspect={720 / 180} narrowAspect={2} build={buildPhi} />
      </div>
    </FigureFrame>
  )
}
