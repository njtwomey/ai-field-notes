import { useCallback, useEffect, useMemo } from 'react'
import palette from '@design/palette.json'
import { cartesian, heatmap, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  Player,
  ResponsiveChart,
  useParams,
  usePlayback,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import {
  BOX,
  densityFrames,
  divergenceAt,
  frameTimes,
  meanOf,
  type Noise,
  particleFrames,
  trajectory,
} from './transport'

type Trace = 'exact' | Noise
const TRACES: { value: Trace; label: string }[] = [
  { value: 'exact', label: 'exact trace only' },
  { value: 'rademacher', label: 'Hutchinson, Rademacher noise' },
  { value: 'gaussian', label: 'Hutchinson, Gaussian noise' },
]
const FRAMES = 121
const TIMES = frameTimes(FRAMES)
const GRID = 40
const PARTICLES = 300
const B = 0.8
const C = 0.2

/**
 * A density carried by a 2-D velocity field over t ∈ [0, 1] (`transport.ts`, integrated with the engine's `odeint`),
 * scrubbed with a player, and the log-density along one trajectory from the instantaneous change of variables, with
 * Hutchinson estimates of it.
 */
export function CnfTransport() {
  const { values, set } = useParams({
    a: 2,
    start: [0.3, -0.5] as [number, number],
    trace: 'rademacher' as Trace,
    draws: 8,
  })
  const t = useTokens()
  const pb = usePlayback(FRAMES, { fps: 60 })
  const { pause, seek } = pb
  const field = useMemo(() => ({ a: values.a, b: B, c: C }), [values.a])
  useEffect(() => {
    pause()
    seek(0)
  }, [field, pause, seek])

  const density = useMemo(() => densityFrames(field, TIMES, GRID), [field])
  const peak = useMemo(() => Math.max(...density.frames.flatMap((f) => f.flat())), [density])
  const swarm = useMemo(() => particleFrames(field, TIMES, PARTICLES, 0), [field])
  const noise: Noise = values.trace === 'exact' ? 'rademacher' : values.trace
  const draws = values.trace === 'exact' ? 1 : values.draws
  const path = useMemo(
    () => trajectory(field, values.start, TIMES, draws, noise, 0),
    [field, values.start, draws, noise],
  )

  const k = Math.min(pb.frame, FRAMES - 1)
  const time = TIMES[k] ?? 0
  const here = path.path[k] ?? [0, 0]
  const logp = path.logDensity[k] ?? 0
  const estimatesNow = path.estimates.map((e) => e[k] ?? 0)

  const buildPlane = useCallback(
    (fig: Figure) => {
      const frame = density.frames[k] ?? []
      const cloud = swarm[k] ?? []
      const trail = path.path.slice(0, k + 1)
      return cartesian(
        [
          heatmap(frame, {
            x: density.grid,
            y: density.grid,
            ramp: palette.sequential,
            range: [0, peak],
            label: '$p_t(x)$',
          }),
          points([
            {
              name: 'particles',
              x: cloud.map((q) => q[0] ?? 0),
              y: cloud.map((q) => q[1] ?? 0),
              colour: t.tab0,
              size: 3,
              opacity: 0.7,
            },
          ]),
          lines([{ name: 'trajectory', x: trail.map((q) => q[0]), y: trail.map((q) => q[1]), colour: t.fg, width: 2 }]),
          points([
            { name: '$x(t)$', x: [here[0]], y: [here[1]], colour: t.fg, symbol: 'diamond', size: 11 },
            {
              name: 'start label',
              x: [values.start[0]],
              y: [values.start[1]],
              symbol: 'none',
              labels: ['$x(0)$'],
              labelOffset: [8, -10],
              labelColour: t.fg,
            },
          ]),
        ],
        {
          figure: fig,
          title: `Density and particles at $t$ = ${formatNumber(time)}`,
          aspect: 'equal',
          legend: false,
          x: { label: '$x_1$', limits: [-BOX, BOX] },
          y: { label: '$x_2$', limits: [-BOX, BOX] },
        },
      )
    },
    [density, peak, swarm, path, k, here, time, values.start, t],
  )

  const buildLog = useCallback(
    (fig: Figure) => {
      const all = [...path.logDensity, ...path.estimates.flat()]
      const lo = Math.min(...all)
      const hi = Math.max(...all)
      const pad = 0.1 * Math.max(hi - lo, 0.5)
      return cartesian(
        [
          lines([
            ...(values.trace === 'exact'
              ? []
              : path.estimates.map((e, i) => ({
                  name: `Hutchinson estimate ${i + 1}`,
                  x: TIMES,
                  y: e,
                  colour: t.muted,
                  width: 1,
                }))),
            { name: 'exact $\\log p_t(x(t))$', x: TIMES, y: path.logDensity, colour: t.tab1, width: 2.5 },
          ]),
          points([{ name: 'now', x: [time], y: [logp], colour: t.fg, symbol: 'diamond', size: 11 }]),
        ],
        {
          figure: fig,
          title: 'Log-density along the trajectory',
          legend: false,
          x: { label: 'time $t$', limits: [0, 1] },
          y: { label: '$\\log p_t(x(t))$', limits: [lo - pad, hi + pad] },
        },
      )
    },
    [path, values.trace, time, logp, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A continuous normalising flow moves density and mass together"
      playback={pb}
      controls={
        <>
          <NumberField
            label="split strength $a$"
            value={values.a}
            onChange={(v) => set({ a: v })}
            min={0}
            max={3}
            step={0.1}
          />
          <Select label="trace" value={values.trace} options={TRACES} onChange={(v) => set({ trace: v })} />
          {values.trace !== 'exact' && (
            <NumberField
              label="noise draws"
              value={values.draws}
              onChange={(v) => set({ draws: v })}
              min={1}
              max={32}
              step={1}
              integer
              ladder={[4, 8, 16]}
            />
          )}
          <div className="w-full">
            <Player controller={pb} stamp={(f) => `$t$ = ${formatNumber(TIMES[f] ?? 0)}`} />
          </div>
        </>
      }
      readouts={[
        {
          label: '$\\mathrm{tr}\\, \\partial f/\\partial x$ at $x(t)$',
          value: formatNumber(divergenceAt(field, here[0], here[1])),
        },
        { label: 'exact $\\log p_t(x(t))$', value: formatNumber(logp) },
        ...(values.trace === 'exact'
          ? []
          : [
              {
                label: `mean of ${draws} estimates`,
                value: formatNumber(meanOf(estimatesNow)),
              },
            ]),
      ]}
      caption="The field $f(x) = (a x_1 \exp(-x_1^2/2),\ 0.8 (x_1^2/2 - 1) - 0.2 x_2)$ pushes a standard normal apart along $x_1$ and bends the two halves upwards; play or scrub $t$ from 0 to 1. Left: the density $p_t$, computed at each grid point by integrating back to $t = 0$ and adding up the trace of the Jacobian, under 300 particles (blue) carried by the same field. The lobes keep a thin bridge of low density because the map stays continuous. Drag the start point $x(0)$; its trajectory is drawn in ink. Right: the log-density along that trajectory (orange) falls where $\mathrm{tr}\, \partial f/\partial x > 0$, near $x_1 = 0$ where the flow spreads out, and rises where the trace is negative. The thin grey lines are Hutchinson estimates, each with its own noise vector $\varepsilon$ held fixed along the path and $\varepsilon^\top (\partial f/\partial x) \varepsilon$ in place of the trace; they scatter around the exact curve and their mean approaches it as draws are added."
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          square
          build={buildPlane}
          overlay={
            <DraggablePoints
              colour={t.tab2}
              points={[values.start]}
              labels={['start of the trajectory, x(0)']}
              constrain={inBox([-BOX, BOX], [-BOX, BOX])}
              onChange={(pts) => {
                const p = pts[0]
                if (p) set({ start: [Number(p[0].toFixed(2)), Number(p[1].toFixed(2))] })
              }}
            />
          }
        />
        <ResponsiveChart className="min-w-0" aspect={1} build={buildLog} />
      </div>
    </FigureFrame>
  )
}
