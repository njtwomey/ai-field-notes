/**
 * HMC on Neal's funnel (centred and non-centred) and a hard banana, leapfrog step by leapfrog step, and four chains
 * each of random-walk Metropolis, MALA and HMC with their ESS and R̂ (omai-engine/sampling, run in `hmc.worker.ts`).
 */
import { useCallback, useEffect, useMemo, useState } from 'react'
import { cartesian, heatmap, lines, points, polygons, type Curve, type Polygon } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { workerStage } from 'omai-render/producer'
import {
  ControlPanel,
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  Player,
  ResponsiveChart,
  Select,
  useJob,
  useParams,
  usePlayback,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { slot } from '@lab/kit/plot/data'
import {
  CHAINS,
  DRAWS,
  ITERATIONS,
  WARMUP,
  targetOf,
  type CompareInput,
  type CompareRow,
  type Iteration,
  type TargetKey,
  type TrajectoryInput,
} from './hmc-study'

const f3 = (v: number) => formatNumber(Number(v.toPrecision(3)))
const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v))
type P2 = [number, number]

// ── Targets, each drawn in plot coordinates ─────────────────────────────────────────────────────────────────────────
//
// The funnel's parameters are (v, x) with v the log-variance; the plot puts x across and v up, the usual picture. The
// non-centred funnel samples two standard normals; its points come back constrained to (v, x) and are drawn on the same
// funnel, so the two parameterisations are compared on one picture.

type View = {
  /** Constrained coordinates → plot coordinates. */
  toPlot: (c: readonly number[]) => P2
  /** Plot coordinates → constrained coordinates. */
  fromPlot: (p: P2) => number[]
  /** The density drawn behind (the centred model's, in plot coordinates). */
  shown: TargetKey
  box: { x: P2; y: P2 }
  labels: { x: string; y: string; first: string; second: string }
  start: P2
}

const FUNNEL_VIEW: Omit<View, 'shown'> = {
  toPlot: (c) => [c[1] ?? 0, c[0] ?? 0],
  fromPlot: ([x, v]) => [v, x],
  box: { x: [-12, 12], y: [-8, 8] },
  labels: { x: 'x', y: 'v (log variance)', first: 'v', second: 'x' },
  start: [0.2, -4.5],
}
const VIEWS: Record<TargetKey, View> = {
  'centred funnel': { ...FUNNEL_VIEW, shown: 'centred funnel' },
  'non-centred funnel': { ...FUNNEL_VIEW, shown: 'centred funnel' },
  'hard banana': {
    toPlot: (c) => [c[0] ?? 0, c[1] ?? 0],
    fromPlot: (p) => [...p],
    shown: 'hard banana',
    box: { x: [-4, 4], y: [-4, 22] },
    labels: { x: 'x', y: 'y', first: 'x', second: 'y' },
    start: [-2.5, 10],
  },
}
const TARGET_OPTIONS: { value: TargetKey; label: string }[] = [
  { value: 'centred funnel', label: 'centred funnel' },
  { value: 'non-centred funnel', label: 'non-centred funnel (x = z·exp(v/2))' },
  { value: 'hard banana', label: 'hard banana' },
]

/** log π of the shown density on a grid in plot coordinates, floored so that the funnel's neck does not wash out. */
function logDensityGrid(view: View, n = 110) {
  const t = targetOf(view.shown)
  const at = (lo: number, hi: number) => Array.from({ length: n }, (_, i) => lo + ((hi - lo) * i) / (n - 1))
  const x = at(view.box.x[0], view.box.x[1])
  const y = at(view.box.y[0], view.box.y[1])
  const z = y.map((yi) => x.map((xj) => Math.max(-12, t.logDensity(view.fromPlot([xj, yi])))))
  return { x, y, z }
}

/** Keep the last finished value while a new one runs. */
function useLastResult<R>(result: R | undefined, initial: R): R {
  const [held, setHeld] = useState(initial)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

const createWorker = () => new Worker(new URL('./hmc.worker.ts', import.meta.url), { type: 'module' })

/** Bars from 0 at integer positions, as polygons (negative heights go down). */
const barShapes = (xs: readonly number[], ys: readonly number[], name: string, colour: string): Polygon[] =>
  xs.flatMap((x, i) => {
    const y = ys[i]
    if (y === undefined || !Number.isFinite(y)) return []
    return [
      {
        name,
        colour,
        opacity: 0.85,
        edges: false,
        points: [
          [x - 0.35, 0],
          [x + 0.35, 0],
          [x + 0.35, y],
          [x - 0.35, y],
        ],
      },
    ]
  })

const NO_ITERATIONS: Iteration[] = []

export function HmcFunnelTrajectories() {
  const tk = useTokens()
  const { values: v, set } = useParams({ target: 'centred funnel' as TargetKey, eps: 0.3, L: 25 })
  const { target: key, eps } = v
  const L = Math.max(2, Math.round(v.L))
  const view = VIEWS[key]
  // Each target keeps its own start, moved by its handle.
  const [starts, setStarts] = useState<Record<TargetKey, P2>>(() => ({
    'centred funnel': VIEWS['centred funnel'].start,
    'non-centred funnel': VIEWS['non-centred funnel'].start,
    'hard banana': VIEWS['hard banana'].start,
  }))
  const start = starts[key]
  const surface = useMemo(() => logDensityGrid(view), [view])

  // The handle follows the pointer at once; the chain (forty trajectories, tens of milliseconds) reruns in the worker on
  // every change, latest wins, so a drag never waits for it: the chain shows dimmed until the newest answer lands.
  const stages = useMemo(
    () => [
      workerStage<unknown, Iteration[]>({
        name: 'running HMC',
        createWorker,
        input: (): TrajectoryInput => ({ kind: 'trajectories', target: key, eps, L, start: view.fromPlot(start) }),
      }),
    ],
    [key, eps, L, start, view],
  )
  const job = useJob<Iteration[]>({ stages, inputs: [key, eps, L, start[0], start[1]] })
  const iterations = useLastResult(job.phase === 'done' ? job.result : undefined, NO_ITERATIONS)
  const stale = job.phase === 'running'

  // Frames: 0 is the start, then L leapfrog points per iteration. A new target starts from its first frame.
  const frameCount = ITERATIONS * L
  const pb = usePlayback(frameCount + 1, { fps: 60 })
  const { pause, seek } = pb
  useEffect(() => {
    pause()
    seek(0)
  }, [key, pause, seek])
  const at = Math.min(pb.frame, frameCount)
  const need = at === 0 ? 0 : Math.floor((at - 1) / L) + 1

  // The played frame as numbers (fi = −1 at the start). A trajectory that turned non-finite stops early; its later
  // frames show its last point.
  const fi = need - 1
  const current = fi >= 0 ? iterations[fi] : undefined
  const currentPoints = useMemo(() => {
    const pts: P2[] = []
    const flat = current?.points ?? []
    for (let j = 0; j + 1 < flat.length; j += 2) pts.push(view.toPlot([flat[j] ?? 0, flat[j + 1] ?? 0]))
    return pts
  }, [current, view])
  const fk = current ? Math.min(((at - 1) % L) + 1, currentPoints.length - 1) : 0
  const finished = fi >= 0 && ((at - 1) % L) + 1 === L ? fi + 1 : Math.max(fi, 0)
  const done = useMemo(() => iterations.slice(0, finished), [iterations, finished])

  const layers = useMemo(() => {
    const toPts = (flat: readonly number[]) => {
      const pts: P2[] = []
      for (let j = 0; j + 1 < flat.length; j += 2) pts.push(view.toPlot([flat[j] ?? 0, flat[j + 1] ?? 0]))
      return pts
    }
    const past = iterations
      .slice(0, Math.max(fi, 0))
      .flatMap((it) => [...toPts(it.points), [Number.NaN, Number.NaN] as P2])
    const partial = currentPoints.slice(0, fk + 1)
    const samples = [start, ...done.map((d) => view.toPlot(d.sample))]
    const divergentStarts = done.flatMap((d, j) => {
      if (!d.divergent) return []
      const prev = j === 0 ? undefined : done[j - 1]
      return [prev ? view.toPlot(prev.sample) : start]
    })
    const xy = (pts: P2[]) => ({ x: pts.map((p) => p[0]), y: pts.map((p) => p[1]) })
    return { past: xy(past), partial: xy(partial), samples: xy(samples), divergent: xy(divergentStarts) }
  }, [iterations, fi, fk, currentPoints, done, start, view])

  const surfaceLayer = useMemo(
    () =>
      heatmap(surface.z, {
        x: surface.x,
        y: surface.y,
        ramp: 'blues',
        colourBar: false,
        opacity: 0.75,
        label: 'log π',
      }),
    [surface],
  )
  const buildPlane = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          surfaceLayer,
          lines([
            { name: 'earlier trajectories', ...layers.past, colour: slot(tk, 1), width: 1, opacity: stale ? 0.4 : 0.8 },
            {
              name: 'current trajectory',
              ...layers.partial,
              colour: slot(tk, 2),
              markers: true,
              opacity: stale ? 0.4 : 1,
            },
          ]),
          points([
            { name: 'samples', ...layers.samples, colour: slot(tk, 3), size: 6, opacity: stale ? 0.4 : 1 },
            ...(layers.divergent.x.length > 0
              ? [{ name: 'divergent start', ...layers.divergent, colour: tk.fg, size: 11, symbol: 'diamond' }]
              : []),
          ]),
        ],
        {
          figure: fig,
          x: { label: view.labels.x, limits: view.box.x },
          y: { label: view.labels.y, limits: view.box.y },
        },
      ),
    [surfaceLayer, layers, stale, tk, view],
  )

  const energy = useMemo(() => {
    const dH = current ? current.dH.slice(0, fk + 1) : [0]
    return { x: dH.map((_, k) => k), y: dH }
  }, [current, fk])
  const buildEnergy = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'zero', x: [0, L], y: [0, 0], colour: tk.muted, dash: 'dashed', width: 1 },
            { name: 'ΔH = H − H₀ along the trajectory', ...energy, colour: slot(tk, 2), markers: true },
          ]),
        ],
        { figure: fig, x: { label: 'leapfrog step', limits: [0, L] }, y: { label: 'H − H₀', limits: [-3, 3] } },
      ),
    [energy, L, tk],
  )

  const perIteration = useMemo(() => {
    const xs = done.map((_, j) => j + 1)
    return {
      ok: barShapes(
        xs,
        done.map((d) => (d.divergent ? Number.NaN : clamp(d.energyError, -3, 3))),
        'final ΔH (clipped to ±3)',
        slot(tk, 0),
      ),
      bad: barShapes(
        xs,
        done.map((d) => (d.divergent ? 3 : Number.NaN)),
        'divergent',
        slot(tk, 3),
      ),
    }
  }, [done, tk])
  const buildFinal = useCallback(
    (fig: Figure) =>
      cartesian([polygons([...perIteration.ok, ...perIteration.bad])], {
        figure: fig,
        x: { label: 'iteration', limits: [0, ITERATIONS + 1] },
        y: { label: 'final ΔH', limits: [-3, 3] },
      }),
    [perIteration],
  )

  const handle = (
    <DraggablePoints
      points={[start]}
      constrain={inBox(view.box.x, view.box.y)}
      colour={slot(tk, 3)}
      radius={9}
      labels={['start']}
      onChange={(pts) => {
        const p = pts[0]
        if (p) setStarts((s) => ({ ...s, [key]: [p[0], p[1]] }))
      }}
    />
  )

  const divergences = done.filter((d) => d.divergent).length
  const accepted = done.filter((d) => d.accepted).length
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="HMC on the funnel and a hard banana, leapfrog step by leapfrog step"
      purpose="A fixed step size that suits the funnel's mouth is unstable in its neck, so trajectories there blow up (divergences); the non-centred parameterisation turns the funnel into a Gaussian and the divergences vanish."
      playback={pb}
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · target">
            <Select
              label="target"
              value={key}
              options={TARGET_OPTIONS}
              onChange={(x: TargetKey) => set({ target: x })}
            />
          </ControlPanel>
          <ControlPanel title="2 · integrator" columns={2}>
            <NumberField
              label="step size ε"
              value={eps}
              onChange={(x) => set({ eps: x })}
              min={0.02}
              max={1}
              step={0.01}
            />
            <NumberField
              label="path length L (steps)"
              value={L}
              onChange={(x) => set({ L: x })}
              min={2}
              max={60}
              step={1}
              integer
            />
          </ControlPanel>
          <div className="w-full">
            <Player
              controller={pb}
              stamp={(p) =>
                `3 · ${p === 0 ? 'start' : `iteration ${Math.floor((p - 1) / L) + 1}, step ${((p - 1) % L) + 1}`}`
              }
            />
          </div>
        </div>
      }
      readouts={[
        { label: 'iteration', value: fi >= 0 ? `${fi + 1} of ${ITERATIONS}` : '0' },
        { label: 'ΔH now', value: current ? f3(current.dH[fk] ?? Number.NaN) : '0' },
        { label: 'divergent trajectories', value: `${divergences} of ${done.length}` },
        { label: 'accepted', value: `${accepted} of ${done.length}` },
      ]}
      caption="Drag the start (the large dot) to rerun the chain from there. Left: log π (floored at −12) with the finished trajectories (thin), the current one up to the played leapfrog step, the samples, and a diamond where each divergent trajectory began. Top right: the energy error H − H₀ along the current trajectory; an exact flow keeps it at 0. Bottom right: the final energy error of each finished trajectory, clipped to ±3; divergent ones (|ΔH| > 1000 or non-finite) are drawn at the top in their own colour. On the centred funnel, started in the neck at v = −4.5 with ε = 0.3, ε is above the neck's stable step (about 2·exp(v/2) ≈ 0.21 there), so trajectories that start there gain energy and are rejected (or diverge) and the chain sticks until one escapes; each return to the neck sticks again. Choose the non-centred funnel and every trajectory keeps |ΔH| small, is accepted, and none diverge. On the non-centred funnel the sampler runs on two standard normals (v = 3z₀, x = z₁·exp(v/2)) and every point is mapped back to (x, v)."
    >
      <div className="grid w-full grid-cols-1 gap-3 md:grid-cols-[1.3fr_1fr]">
        <ResponsiveChart className="min-w-0" aspect={1} build={buildPlane} overlay={handle} />
        <div className="flex min-w-0 flex-col gap-2">
          <ResponsiveChart aspect={1.6} build={buildEnergy} />
          <ResponsiveChart aspect={1.6} build={buildFinal} />
        </div>
      </div>
    </FigureFrame>
  )
}

// ── Several chains: ESS and R̂ of random-walk MH, MALA and HMC ────────────────────────────────────────────────────────

const NO_ROWS: CompareRow[] = []
const STEPS = Array.from({ length: DRAWS }, (_, i) => i + WARMUP + 1)

export function HmcSamplerComparison() {
  const tk = useTokens()
  const { values: v, set } = useParams({ target: 'centred funnel' as TargetKey, eps: 0.3, L: 25 })
  const { target: key, eps } = v
  const L = Math.max(2, Math.round(v.L))
  // Twelve chains of 700 steps (seconds with HMC's L gradients per draw): in the worker, the last result held.
  const stages = useMemo(
    () => [
      workerStage<unknown, CompareRow[]>({
        name: 'running the chains',
        createWorker,
        input: (): CompareInput => ({ kind: 'compare', target: key, eps, L }),
      }),
    ],
    [key, eps, L],
  )
  const job = useJob<CompareRow[]>({ stages, inputs: [key, eps, L] })
  const results = useLastResult(job.phase === 'done' ? job.result : undefined, NO_ROWS)
  const stale = job.phase === 'running'
  const names = VIEWS[key].labels

  const build = useCallback(
    (fig: Figure) => {
      const curves: Curve[] = results.map((r, j) => ({
        name: r.name,
        x: STEPS,
        y: r.trace,
        colour: slot(tk, j + 2),
        width: 1,
        opacity: stale ? 0.4 : 1,
      }))
      return cartesian([lines(curves)], {
        figure: fig,
        x: { label: 'step', limits: [WARMUP, WARMUP + DRAWS] },
        y: { label: names.first },
      })
    },
    [results, stale, tk, names],
  )
  const ess = (x: number) => formatNumber(Math.round(x))
  const rhat = (x: number) => x.toFixed(3)
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Four chains each: ESS and R̂ of random-walk MH, MALA and HMC"
      purpose="On the centred funnel every sampler under-explores v, which shows as a small bulk ESS and an R̂ above 1.01; the non-centred funnel is easy for all three, and HMC's long, gradient-guided moves give it the largest ESS per draw."
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · target">
            <Select
              label="target"
              value={key}
              options={TARGET_OPTIONS}
              onChange={(x: TargetKey) => set({ target: x })}
            />
          </ControlPanel>
          <ControlPanel title="2 · HMC" columns={2}>
            <NumberField
              label="step size ε"
              value={eps}
              onChange={(x) => set({ eps: x })}
              min={0.02}
              max={1}
              step={0.01}
            />
            <NumberField
              label="path length L (steps)"
              value={L}
              onChange={(x) => set({ L: x })}
              min={2}
              max={60}
              step={1}
              integer
            />
          </ControlPanel>
        </div>
      }
      readouts={stale ? [{ label: 'chains', value: `running ${Math.round(job.progress * 100)}%` }] : []}
      caption={`Each sampler runs ${CHAINS} chains of ${DRAWS} draws after ${WARMUP} warm-up steps from dispersed starts: random-walk MH with proposal sd 1, MALA with step 0.1, HMC with the ε and L above (L gradient evaluations per draw, so HMC does L times the work of MALA). The table gives the bulk ESS (rank-normalised, split chains) of each coordinate out of ${CHAINS * DRAWS} draws and the rank-normalised split R̂, red above 1.01. The chart is chain 1's trace of ${names.first} for each sampler. On the funnel, v is the hard coordinate: the centred chains stick in the neck.`}
    >
      <div className="flex w-full flex-col gap-3">
        <ResponsiveChart aspect={720 / 280} narrowAspect={1.6} build={build} />
        <div className={`max-w-full overflow-x-auto ${stale ? 'opacity-50' : ''}`}>
          <table className="text-xs whitespace-nowrap">
            <thead className="text-muted-foreground">
              <tr>
                <th className="pr-4 text-left font-normal">sampler</th>
                <th className="px-2 text-right font-normal">ESS {names.first}</th>
                <th className="px-2 text-right font-normal">ESS {names.second}</th>
                <th className="px-2 text-right font-normal">R̂ {names.first}</th>
                <th className="px-2 text-right font-normal">R̂ {names.second}</th>
                <th className="px-2 text-right font-normal">acceptance</th>
                <th className="pl-2 text-right font-normal">divergent</th>
              </tr>
            </thead>
            <tbody className="font-mono tabular-nums">
              {results.map((r, j) => (
                <tr key={r.name}>
                  <td className="pr-4 font-sans">
                    <span
                      aria-hidden
                      className="mr-1.5 inline-block size-2 rounded-full"
                      style={{ background: slot(tk, j + 2) }}
                    />
                    {r.name}
                  </td>
                  <td className="px-2 text-right">{ess(r.essFirst)}</td>
                  <td className="px-2 text-right">{ess(r.essSecond)}</td>
                  <td className={`px-2 text-right ${r.rhatFirst > 1.01 ? 'text-destructive' : ''}`}>
                    {rhat(r.rhatFirst)}
                  </td>
                  <td className={`px-2 text-right ${r.rhatSecond > 1.01 ? 'text-destructive' : ''}`}>
                    {rhat(r.rhatSecond)}
                  </td>
                  <td className="px-2 text-right">{f3(r.rate)}</td>
                  <td className="pl-2 text-right">{r.name === 'HMC' ? r.divergent : '–'}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </FigureFrame>
  )
}
