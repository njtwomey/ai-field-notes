import { useCallback, useMemo } from 'react'
import { RK4, rkStep } from 'omai-engine/dynamics/ode'
import { tensor, toFlat, type Value } from 'omai-engine/tensor'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, Player, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { useKeptPlayback } from '../_shared/figure'
import { amplitude, blobSheet, linearRate, perturbedSheet } from './sheet'

/** Frames kept for the player. */
const FRAMES = 120

const fmt = (v: number) => formatNumber(v)

/** Krasny's vortex-blob sheet rolling up, with its amplitude against the linear growth law. */
export function SheetRollUp() {
  const tk = useTokens()
  const { values, set } = useParams({ blobs: 150, delta: 0.2, eps: 0.01, duration: 3, dt: 0.01 })
  const { blobs, delta, eps, duration, dt } = values

  const run = useMemo(() => {
    const steps = Math.max(1, Math.round(duration / dt))
    const every = Math.max(1, Math.round(steps / FRAMES))
    // RK4 steps of dt, keeping every `every`-th step and the last.
    const f = blobSheet(blobs, delta)
    const z0 = perturbedSheet(blobs, eps)
    let z: Value = tensor(z0)
    let time = 0
    const frames = [z0]
    const times = [0]
    for (let k = 1; k <= steps; k++) {
      z = rkStep(f, time, z, dt, RK4)
      time += dt
      if (k % every === 0 || k === steps) {
        frames.push(toFlat(z))
        times.push(time)
      }
    }
    return { frames, times, amps: frames.map(amplitude) }
  }, [blobs, delta, eps, duration, dt])

  const count = run.frames.length
  const playback = useKeptPlayback(count)
  const at = Math.min(playback.frame, count - 1)
  const z = run.frames[at]

  // The sheet over one period, closed by the first blob shifted one period to the right.
  const sheet = useMemo(() => {
    const x: number[] = []
    const y: number[] = []
    for (let j = 0; j <= blobs; j++) {
      const k = j % blobs
      x.push(z[2 * k] + (j === blobs ? 1 : 0))
      y.push(z[2 * k + 1])
    }
    return { x, y }
  }, [z, blobs])

  const sigma = linearRate(1, blobs, delta)
  const shortest = Math.floor(blobs / 2)
  const sigmaShort = linearRate(shortest, blobs, delta)
  const sigmaShortBare = linearRate(shortest, blobs, 0)
  const growth = useMemo(() => {
    const t = run.times
    return {
      blob: t.map((s) => eps * Math.exp(sigma * s)),
      sheet: t.map((s) => eps * Math.exp(Math.PI * s)),
    }
  }, [run, eps, sigma])

  const buildSheet = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'sheet', x: sheet.x, y: sheet.y, colour: tk.tab0, width: 1.5 }]),
          points([{ name: 'blobs', x: sheet.x.slice(0, blobs), y: sheet.y.slice(0, blobs), colour: tk.tab0, size: 3 }]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: '$x$', limits: [0, 1] },
          y: { label: '$y$', limits: [-0.32, 0.32] },
        },
      ),
    [sheet, blobs, tk],
  )
  const buildGrowth = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'measured amplitude',
              x: run.times.slice(0, at + 1),
              y: run.amps.slice(0, at + 1),
              colour: tk.tab0,
            },
            {
              name: '$\\varepsilon e^{\\sigma t}$, $\\delta$-sheet',
              x: run.times,
              y: growth.blob,
              colour: tk.tab1,
              dash: 'dashed',
            },
            {
              name: '$\\varepsilon e^{\\pi t}$, sharp sheet',
              x: run.times,
              y: growth.sheet,
              colour: tk.muted,
              dash: 'dashed',
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: '$t$', limits: [0, duration] },
          y: { label: 'amplitude', scale: 'log', limits: [eps / 2, 1] },
        },
      ),
    [run, at, growth, duration, eps, tk],
  )

  return (
    <FigureFrame
      readouts={[
        { label: '$t$', value: fmt(run.times[at]), group: 'now' },
        { label: 'amplitude', value: fmt(run.amps[at]), group: 'now' },
        { label: '$\\sigma$, wavelength 1 ($\\delta$-sheet)', value: fmt(sigma), group: 'linear growth rates' },
        { label: '$\\sigma$, wavelength 1 (sharp sheet)', value: fmt(Math.PI), group: 'linear growth rates' },
        {
          label: `$\\sigma$, wavelength 1/${shortest} ($\\delta$-sheet)`,
          value: fmt(sigmaShort),
          group: 'linear growth rates',
        },
        {
          label: `$\\sigma$, wavelength 1/${shortest} ($\\delta = 0$)`,
          value: fmt(sigmaShortBare),
          group: 'linear growth rates',
        },
      ]}
      title="Vortex-sheet roll-up"
      width="fill"
      height="auto"
      playback={playback}
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap items-end gap-3">
            <NumberField
              label="blobs $N$"
              value={blobs}
              onChange={(v) => set({ blobs: v })}
              min={16}
              max={400}
              integer
              ladder={[64, 100, 150, 200, 300]}
            />
            <NumberField
              label="smoothing $\delta$"
              value={delta}
              onChange={(v) => set({ delta: v })}
              min={0}
              max={1}
              ladder={[0, 0.05, 0.1, 0.2, 0.3, 0.5]}
            />
            <NumberField
              label="amplitude $\varepsilon$"
              value={eps}
              onChange={(v) => set({ eps: v })}
              min={0.0001}
              max={0.1}
              ladder={[0.001, 0.005, 0.01, 0.03]}
            />
            <NumberField
              label="duration $t$"
              value={duration}
              onChange={(v) => set({ duration: v })}
              min={0.01}
              max={8}
              ladder={[1, 2, 3, 4]}
            />
            <NumberField
              label="RK4 step $\Delta t$"
              value={dt}
              onChange={(v) => set({ dt: v })}
              min={0.0005}
              max={0.05}
              ladder={[0.005, 0.01, 0.02]}
            />
          </div>
          <div className="flex flex-col gap-1">
            <span className="text-xs text-muted-foreground">time</span>
            <Player controller={playback} stamp={(v) => `$t$ = ${formatNumber(run.times[Math.min(v, count - 1)])}`} />
          </div>
        </div>
      }
      caption="One period of a vortex sheet carrying unit circulation, discretised by $N$ blobs (dots) and started on the growing mode with amplitude $\varepsilon$. The flow above the sheet moves left at $1/2$ and the flow below moves right at $1/2$. Play the time: the wave grows, steepens and rolls up into a spiral around $x = 1/2$. The lower chart compares the measured amplitude (half the height of the sheet) with the linear law $\varepsilon e^{\sigma t}$. Set $\delta$ to 0 for Rosenhead's point vortices: the shortest waves then grow fastest, they amplify rounding errors, and the sheet turns ragged by about $t = 0.3$. Larger $\delta$ slows the roll-up and gives fewer, fatter turns."
    >
      <div className="flex flex-col gap-3">
        <ResponsiveChart aspect={720 / 300} narrowAspect={1.4} build={buildSheet} />
        <ResponsiveChart aspect={720 / 200} narrowAspect={1.8} build={buildGrowth} />
      </div>
    </FigureFrame>
  )
}
