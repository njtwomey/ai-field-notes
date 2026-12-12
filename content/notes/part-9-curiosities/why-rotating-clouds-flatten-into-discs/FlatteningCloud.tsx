import { useCallback, useEffect, useMemo, useState } from 'react'
import { cartesian, lines, points, type Layer } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  useJob,
  useParams,
  usePlayback,
  useTokens,
  useSettled,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import type { CloudRun } from './cloud.stage'

const BOX = 2.5
/** Steps between kept frames. */
const EVERY = 2
const NEIGHBOURS = 8
const REFRESH = 4
const DISPERSION = 0.3

const norm = (v: readonly number[]) => Math.hypot(v[0], v[1], v[2])
const fmt = (v: number | undefined) => (v === undefined ? '—' : formatNumber(v))

/** The latest finished run, held while a new one computes. */
function useLastResult<R>(result: R | undefined): R | undefined {
  const [held, setHeld] = useState<R | undefined>(result)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

/**
 * A rotating cloud of test particles around a central mass, with a torque-free pairwise drag between neighbours in
 * place of inelastic collisions. The run is computed once per setting (in the stage worker) and scrubbed with the
 * player: top and edge-on views, the energy, the axis ratio and the angular momentum in time.
 */
export function FlatteningCloud() {
  const tk = useTokens()
  const { values, set } = useParams({ spin: 0.8, dissipation: 0.3, n: 400, steps: 800, stepSize: 0.025, seed: 1 })

  // The run starts once the settings have rested for 200 ms.
  const options = useMemo(
    () => ({
      n: values.n,
      spin: values.spin,
      dissipation: values.dissipation,
      dispersion: DISPERSION,
      neighbours: NEIGHBOURS,
      stepSize: values.stepSize,
      steps: values.steps,
      every: EVERY,
      refresh: REFRESH,
      seed: values.seed,
    }),
    [values.n, values.spin, values.dissipation, values.stepSize, values.steps, values.seed],
  )
  const settled = useSettled(options)
  const stages = useMemo(
    () => [
      contentStage<undefined, CloudRun>({
        name: 'simulating',
        module: 'why-rotating-clouds-flatten-into-discs/cloud',
        fn: 'flatten',
        input: () => settled,
      }),
    ],
    [settled],
  )
  const job = useJob<CloudRun>({ stages, inputs: [settled] })
  const r = useLastResult(job.phase === 'done' ? job.result : undefined)
  const stale = job.phase === 'running' || settled !== options

  // The player restarts at step 0 whenever the run changes.
  const count = r?.frames.length ?? 1
  const playback = usePlayback(count, { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [r, pause, seek])
  const k = Math.min(playback.frame, count - 1)
  const f = r?.frames[k]
  const p = r?.pos[k]
  const tEnd = r ? r.t[r.t.length - 1] : values.steps * values.stepSize

  const eRange = useMemo((): [number, number] => {
    if (!r) return [-1, 0]
    const lo = Math.min(...r.energy)
    const hi = Math.max(...r.energy)
    const pad = 0.05 * (hi - lo || 1)
    return [lo - pad, hi + pad]
  }, [r])

  const opacity = stale ? 0.4 : 1
  const buildView = useCallback(
    (which: 'y' | 'z') => (fig: Figure) =>
      cartesian(
        p
          ? [
              points([
                {
                  name: which === 'y' ? 'particles (top view)' : 'particles (edge-on)',
                  x: p.x,
                  y: which === 'y' ? p.y : p.z,
                  colour: tk.tab0,
                  size: 3,
                  opacity,
                },
              ]),
            ]
          : [],
        {
          figure: fig,
          aspect: 'equal',
          legend: false,
          x: { label: 'x', limits: [-BOX, BOX] },
          y: { label: which === 'y' ? 'y' : 'z (along the spin axis)', limits: [-BOX, BOX] },
        },
      ),
    [p, opacity, tk],
  )
  const buildTop = useMemo(() => buildView('y'), [buildView])
  const buildEdge = useMemo(() => buildView('z'), [buildView])
  const buildEnergy = useCallback(
    (fig: Figure) => {
      const layers: Layer[] = []
      if (r && f) {
        layers.push(
          lines([
            { name: 'E (whole run)', x: r.t, y: r.energy, colour: tk.muted },
            { name: 'E', x: r.t.slice(0, k + 1), y: r.energy.slice(0, k + 1), colour: tk.tab1, opacity },
          ]),
          points([{ name: 'now', x: [f.time], y: [f.energy], colour: tk.fg }]),
        )
      }
      return cartesian(layers, {
        figure: fig,
        x: { label: 't', limits: [0, tEnd] },
        y: { label: 'energy per particle E', limits: eRange },
      })
    },
    [r, f, k, tEnd, eRange, opacity, tk],
  )
  const buildRatios = useCallback(
    (fig: Figure) => {
      const layers: Layer[] = []
      if (r && f) {
        layers.push(
          lines([
            { name: 'c/a (whole run)', x: r.t, y: r.axis, colour: tk.muted },
            { name: '|L| / |L₀| (whole run)', x: r.t, y: r.lRatio, colour: tk.muted },
            { name: 'axis ratio c/a', x: r.t.slice(0, k + 1), y: r.axis.slice(0, k + 1), colour: tk.tab2 },
            { name: '|L| / |L₀|', x: r.t.slice(0, k + 1), y: r.lRatio.slice(0, k + 1), colour: tk.tab0 },
          ]),
          points([{ name: 'now', x: [f.time, f.time], y: [f.axisRatio, r.lRatio[k]], colour: tk.fg }]),
        )
      }
      return cartesian(layers, {
        figure: fig,
        x: { label: 't', limits: [0, tEnd] },
        y: { label: 'ratio', limits: [0, 1.1] },
      })
    },
    [r, f, k, tEnd, tk],
  )

  return (
    <FigureFrame
      readouts={[
        {
          label: 'energy per particle E',
          value: fmt(f?.energy),
          group: f ? `at t = ${f.time.toFixed(2)}` : 'computing…',
        },
        { label: 'axis ratio c/a', value: fmt(f?.axisRatio), group: f ? `at t = ${f.time.toFixed(2)}` : 'computing…' },
        {
          label: 'rms radius in the plane',
          value: fmt(f?.radius),
          group: f ? `at t = ${f.time.toFixed(2)}` : 'computing…',
        },
        { label: 'rms height', value: fmt(f?.height), group: f ? `at t = ${f.time.toFixed(2)}` : 'computing…' },
        { label: '|L| per particle', value: fmt(f ? norm(f.angularMomentum) : undefined), group: 'angular momentum' },
        {
          label: 'relative change in |L| since t = 0',
          value: fmt(r ? r.lRatio[k] - 1 : undefined),
          group: 'angular momentum',
        },
        { label: 'net torque of the drag |Σ r × F| / n', value: fmt(f?.dragTorque), group: 'angular momentum' },
      ]}
      title="A spinning cloud settles into a disc"
      width="fill"
      height="auto"
      playback={playback}
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap items-end gap-3">
            <NumberField
              label="initial spin s (fraction of circular speed)"
              value={values.spin}
              onChange={(v) => set({ spin: v })}
              min={0}
              max={1}
              step={0.05}
            />
            <NumberField
              label="drag rate γ per pair"
              value={values.dissipation}
              onChange={(v) => set({ dissipation: v })}
              min={0}
              max={1}
              step={0.05}
            />
            <NumberField
              label="particles n"
              value={values.n}
              onChange={(v) => set({ n: v })}
              min={50}
              max={600}
              integer
              ladder={[200, 300, 400, 500]}
              slider={false}
            />
            <NumberField
              label="RK4 steps"
              value={values.steps}
              onChange={(v) => set({ steps: v })}
              min={50}
              max={4000}
              integer
              ladder={[400, 800, 1600]}
              slider={false}
            />
            <NumberField
              label="step size h"
              value={values.stepSize}
              onChange={(v) => set({ stepSize: v })}
              min={0.001}
              max={0.1}
              ladder={[0.0125, 0.025, 0.05]}
              slider={false}
            />
            <NumberField
              label="seed"
              value={values.seed}
              onChange={(v) => set({ seed: v })}
              min={0}
              max={999}
              integer
              slider={false}
            />
          </div>
          <div className="flex flex-col gap-1">
            <span className="text-xs text-muted-foreground">time</span>
            <Player
              controller={playback}
              stamp={(i) =>
                r
                  ? `t = ${r.t[Math.min(i, r.t.length - 1)].toFixed(2)}`
                  : `computing… ${Math.round(100 * job.progress)}%`
              }
            />
          </div>
        </div>
      }
      caption={
        <>
          {values.n} test particles around a central mass (G = M = 1, softening 0.2) start in a shell between radii 0.5
          and 1.5, rotating about z at s times the circular speed, with random velocities of 0.3 times it. Each
          neighbour pair feels a drag along the line joining the two, at rate γ. Play to watch the vertical motion die
          first: the edge-on view (top right) thins to a sheet while the top view (top left) stays round. Bottom left:
          the energy per particle falls. Bottom right: the axis ratio c/a falls towards 0 and |L|/|L₀| stays at 1. The
          drag&apos;s net torque is zero to rounding; the small change in |L| is the RK4 truncation error, which falls
          as h⁴. Set s = 0 for the control: the ball shrinks into the centre. Set γ = 0 and nothing settles.
        </>
      }
    >
      <div className="flex flex-col gap-3">
        <div className="grid gap-3 sm:grid-cols-2">
          <ResponsiveChart className="min-w-0" square build={buildTop} />
          <ResponsiveChart className="min-w-0" square build={buildEdge} />
          <ResponsiveChart className="min-w-0" aspect={1.5} narrowAspect={1.5} build={buildEnergy} />
          <ResponsiveChart className="min-w-0" aspect={1.5} narrowAspect={1.5} build={buildRatios} />
        </div>
      </div>
    </FigureFrame>
  )
}
