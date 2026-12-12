import { useCallback, useMemo } from 'react'
import { cartesian, lines, points, type Layer } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  Choice,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  Toggle,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { ReadoutGroups, useKeptPlayback } from '../_shared/figure'
import { envelope, exactEllipse, keplerRuns, MAX_STEPS, type KeplerRun, type SymplecticMethod } from './physics'

const fmt = (v: number) => formatNumber(v)
const TAU = 2 * Math.PI
/** Errors below this are drawn at it on the log axis. */
const FLOOR = 1e-16

const METHOD_LABEL: Record<SymplecticMethod, string> = {
  leapfrog: 'leapfrog',
  'velocity-verlet': 'velocity Verlet',
  'symplectic-euler': 'symplectic Euler',
}

type Drawn = {
  name: string
  slot: number
  run: KeplerRun
  energy: { t: number[]; y: number[] }
}

const METHODS: { value: SymplecticMethod; label: string }[] = [
  { value: 'leapfrog', label: 'leapfrog' },
  { value: 'velocity-verlet', label: 'velocity Verlet' },
]

export function EnergyDrift() {
  const tk = useTokens()
  const { values, set } = useParams({
    ecc: 0.6,
    h: 0.05,
    periods: 300,
    method: 'leapfrog' as SymplecticMethod,
    logScale: false as boolean,
  })
  const { ecc, h, periods, method, logScale } = values
  const slotColour = (slot: number) => (slot === 0 ? tk.tab0 : tk.tab1)

  const computed = useMemo(() => {
    const { steps, per, rk4, sympl } = keplerRuns(ecc, h, periods, method)
    const make = (name: string, slot: number, run: KeplerRun): Drawn => ({
      name,
      slot,
      run,
      energy: envelope(run.dE, h),
    })
    return {
      steps,
      per,
      runs: [make('RK4', 0, rk4), make(METHOD_LABEL[method], 1, sympl)],
    }
  }, [ecc, h, periods, method])
  const { steps, per, runs } = computed
  const done = (steps * h) / TAU

  // Frame k shows period k: the orbit over it, the pericentres so far and the energy error up to time kT.
  const count = Math.max(2, Math.floor(done) + 1)
  const playback = useKeptPlayback(count)
  const k = playback.frame
  const lastStep = Math.min(steps, Math.round((k * TAU) / h))
  const firstStep = Math.max(0, lastStep - per)

  const ellipse = useMemo(() => exactEllipse(ecc), [ecc])
  const drawn = runs.map((r) => {
    const upto = upToTime(r.energy.t, k * TAU)
    const e = r.energy.y.slice(0, upto + 1)
    return {
      ...r,
      x: r.run.x.slice(firstStep, lastStep + 1),
      y: r.run.y.slice(firstStep, lastStep + 1),
      px: r.run.peri.x.slice(0, Math.floor(lastStep / per)),
      py: r.run.peri.y.slice(0, Math.floor(lastStep / per)),
      et: r.energy.t.slice(0, upto + 1),
      ey: logScale ? e.map((v) => Math.max(FLOOR, Math.abs(v))) : e,
      dE: r.run.dE[lastStep] ?? NaN,
      dL: r.run.dL[lastStep] ?? NaN,
      omega: r.run.omega[lastStep] ?? NaN,
    }
  })
  const allE = runs.flatMap((r) => r.energy.y)
  const eRange: [number, number] = logScale
    ? [1e-12, Math.max(1e-10, ...allE.map(Math.abs)) * 2]
    : [Math.min(0, ...allE) * 1.05, Math.max(0, ...allE) * 1.05 || 1e-6]

  const buildOrbit = useCallback(
    (fig: Figure) => {
      const layers: Layer[] = [
        lines([
          { name: 'exact orbit', x: ellipse.x, y: ellipse.y, colour: tk.muted, dash: 'dashed' },
          ...drawn.map((d) => ({ name: d.name, x: d.x, y: d.y, colour: slotColour(d.slot) })),
        ]),
      ]
      const peri = drawn.filter((d) => d.px.length > 0)
      layers.push(
        points([
          ...peri.map((d) => ({
            name: `${d.name} pericentres`,
            x: d.px,
            y: d.py,
            colour: slotColour(d.slot),
            size: 5,
            opacity: 0.6,
          })),
          { name: 'mass', x: [0], y: [0], colour: tk.fg, size: 9 },
        ]),
      )
      return cartesian(layers, {
        figure: fig,
        aspect: 'equal',
        x: { label: 'x', limits: [-2, 2] },
        y: { label: 'y', limits: [-2, 2] },
      })
    },
    [ellipse, drawn, tk],
  )
  const buildEnergy = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(
            drawn.map((d) => ({
              name: d.name,
              x: d.et.map((t) => t / TAU),
              y: d.ey,
              colour: slotColour(d.slot),
              width: 1,
            })),
          ),
        ],
        {
          figure: fig,
          x: { label: 'time t (periods)', limits: [0, Math.max(1, done)], format: (v) => fmt(v) },
          y: {
            label: logScale ? '|H − H₀|' : 'H − H₀',
            limits: eRange,
            ...(logScale ? { scale: 'log' as const } : {}),
          },
        },
      ),
    [drawn, done, logScale, eRange[0], eRange[1], tk],
  )

  return (
    <FigureFrame
      title="RK4 against a symplectic method on a Kepler orbit"
      width="fill"
      height="auto"
      playback={playback}
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap items-end gap-3">
            <NumberField
              label="eccentricity e"
              value={ecc}
              onChange={(v) => set({ ecc: v })}
              min={0}
              max={0.9}
              step={0.01}
            />
            <NumberField
              label="step size h"
              value={h}
              onChange={(v) => set({ h: v })}
              min={0.001}
              max={0.5}
              ladder={[0.01, 0.02, 0.05, 0.1, 0.2]}
              slider={false}
            />
            <NumberField
              label="periods"
              value={periods}
              onChange={(v) => set({ periods: v })}
              min={1}
              max={1000}
              integer
              ladder={[10, 100, 200, 500, 1000]}
              slider={false}
            />
            <Choice label="symplectic method" value={method} options={METHODS} onChange={(v) => set({ method: v })} />
            <Toggle label="log |H − H₀|" value={logScale} onChange={(v) => set({ logScale: v })} />
          </div>
          <div className="flex flex-col gap-1">
            <span className="text-xs text-muted-foreground">period</span>
            <Player controller={playback} stamp={(i) => `period ${i} of ${Math.floor(done)}`} />
          </div>
        </div>
      }
      caption="The Kepler orbit with semi-major axis 1 and eccentricity e (units with G M = 1, period 2π), started at pericentre and integrated with the same step h by RK4 and by a symplectic method. Left: the orbit during the current period, the exact ellipse (dashed) and the pericentre at the end of every period so far (dots), from the eccentricity vector; ω is its angle in degrees. Right: the energy error H − H₀ against time, thinned to its envelope. Play to advance one period per frame. The symplectic method's error stays in a fixed band; RK4's error grows in proportion to time, so its orbit shrinks. The symplectic orbit keeps its size and shape but precesses steadily. The symplectic method also keeps the angular momentum h exactly, to rounding; RK4 loses it. Type a step size or a number of periods, or pick a suggestion; runs are cut at 200 000 steps."
    >
      <div className="flex flex-col gap-3">
        <div className="grid items-start gap-3 md:grid-cols-[1fr_1.4fr]">
          <ResponsiveChart className="min-w-0" square build={buildOrbit} />
          <ResponsiveChart className="min-w-0" aspect={1.4} narrowAspect={1.4} build={buildEnergy} />
        </div>
        <ReadoutGroups
          groups={[
            {
              title: `after ${k} periods`,
              items: drawn.map((d) => ({
                label: `${d.name}: H − H₀, h − h₀, ω`,
                value: `${fmt(d.dE)}, ${fmt(d.dL)}, ${fmt(d.omega)}°`,
              })),
            },
            {
              title: 'cost',
              items: [
                {
                  label: 'steps per integrator',
                  value: steps < Math.round((periods * TAU) / h) ? `${steps} (capped at ${MAX_STEPS})` : steps,
                },
                { label: 'force evaluations per step (RK4, symplectic)', value: '4, 1' },
              ],
            },
          ]}
        />
      </div>
    </FigureFrame>
  )
}

/** The index of the last entry of an ascending `ts` at or before `t` (0 if none). */
function upToTime(ts: readonly number[], t: number): number {
  let lo = 0
  let hi = ts.length - 1
  if (hi < 0 || ts[0] > t) return 0
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1
    if (ts[mid] <= t + 1e-9) lo = mid
    else hi = mid - 1
  }
  return lo
}
