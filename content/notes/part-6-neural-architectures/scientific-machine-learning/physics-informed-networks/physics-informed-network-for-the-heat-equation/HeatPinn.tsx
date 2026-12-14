import { useCallback, useEffect, useMemo, useState } from 'react'
import { cartesian, heatmap, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  useJob,
  useParams,
  usePlayback,
  useTokens,
} from 'omai-render/react'
import { contentStage } from '@/workers/stage'
import { decades, divergingRamp, panel, stepStamp } from '../_shared/figure-helpers'
import type { PinnRunInput, SweepPoint } from '../_shared/pinn-runs.stage'
import { rowsOf } from '../_shared/useSlicedRuns'
import { usePinnRun } from '../_shared/useStreamedRun'

const PANEL = 230
/** Collocation counts of the sweep. */
const COUNTS = [4, 8, 16, 32, 64]

/**
 * A physics-informed network trained on the heat equation u_t = κu_xx from u(x, 0) = sin πx with zero ends (the
 * category's `pinnVariantRun` on `heatProblem`, trained in the stage worker), against the exact solution
 * e^{−κπ²t} sin πx.
 */
export function HeatPinn() {
  const { values, set } = useParams({
    kappa: 0.1,
    collocation: 64,
    width: 12,
    adamSteps: 300,
    rate: 0.005,
    lbfgsSteps: 100,
    seed: 0,
  })
  const { kappa, collocation, width, adamSteps, rate, lbfgsSteps, seed } = values
  const input = useMemo<PinnRunInput>(
    () => ({
      problem: 'heat',
      coefficient: kappa,
      options: {
        hidden: [width, width],
        collocation,
        initialPoints: 50,
        boundaryPoints: 25,
        adamSteps,
        learningRate: rate,
        lbfgsSteps,
        seed,
        grid: [41, 21],
        every: 25,
      },
    }),
    [kappa, collocation, width, adamSteps, rate, lbfgsSteps, seed],
  )
  const { snapshots, running, progress, error } = usePinnRun(input)
  const count = Math.max(1, snapshots.length)
  // A finished run opens on its last snapshot; the player scrubs back through the training.
  const playback = usePlayback(count, { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(snapshots.length - 1)
  }, [snapshots, pause, seek])
  const s = snapshots[Math.min(playback.frame, snapshots.length - 1)]
  const [slice, setSlice] = useState(0.5)
  const t = useTokens()

  const view = useMemo(() => {
    if (!s || !s.solution) return null
    const nx = s.xs.length
    const solution = s.solution
    const error = s.prediction.map((v, i) => v - solution[i])
    const row = Math.round(slice * (s.ts.length - 1)) * nx
    return {
      xs: s.xs,
      ts: s.ts,
      error: rowsOf(error, nx),
      scale: Math.max(1e-6, ...error.map(Math.abs)),
      exact: solution.slice(row, row + nx),
      network: s.prediction.slice(row, row + nx),
      px: s.collocation.filter((_, i) => i % 2 === 0),
      pt: s.collocation.filter((_, i) => i % 2 === 1),
    }
  }, [s, slice])

  const errorMap = useCallback(
    (fig: Figure) =>
      cartesian(
        view
          ? [
              heatmap(view.error, {
                x: view.xs,
                y: view.ts,
                ramp: divergingRamp(t),
                centre: 0,
                range: [-view.scale, view.scale],
                label: '$u_\\theta - u$',
              }),
              ...(view.px.length > 0
                ? [points([{ name: 'collocation points', x: view.px, y: view.pt, colour: t.muted, size: 3 }])]
                : []),
            ]
          : [],
        {
          figure: fig,
          title: 'error $u_\\theta - u$',
          legend: false,
          x: { label: '$x$', limits: [-1, 1] },
          y: { label: '$t$', limits: [0, 1] },
        },
      ),
    [view, t],
  )
  const sliceChart = useCallback(
    (fig: Figure) =>
      cartesian(
        view
          ? [
              lines([
                { name: 'exact', x: view.xs, y: view.exact, colour: t.muted, dash: 'dashed' },
                { name: 'network', x: view.xs, y: view.network, colour: t.tab0, width: 2.5 },
              ]),
            ]
          : [],
        {
          figure: fig,
          title: `$u(x, t)$ at $t$ = ${slice.toFixed(2)}`,
          x: { label: '$x$', limits: [-1, 1] },
          y: { label: '$u$', limits: [-1.1, 1.1] },
        },
      ),
    [view, slice, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The heat equation, learned"
      playback={playback}
      caption={`The heat equation $u_t = \\kappa u_{xx}$ on $[-1, 1] \\times [0, 1]$ from $u(x, 0) = \\sin \\pi x$ with $u(\\pm 1, t) = 0$, whose solution is $e^{-\\kappa \\pi^2 t} \\sin \\pi x$. A network with two hidden layers of tanh units is trained in the compute worker on the residual at a scrambled Sobol set of collocation points (dots) and the misfits at 50 initial and $2 \\times 25$ boundary points, by Adam, then L-BFGS. The player scrubs the snapshots of the finished run.${running ? ` (Training: ${Math.round(100 * progress)}%.)` : ''} Left: the error $u_\\theta - u$ over the domain. Drag the horizontal line to choose the time of the slice on the right, where the network (solid) is drawn over the exact solution (dashed).`}
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap gap-3">
            <NumberField
              label="diffusivity $\kappa$"
              value={kappa}
              onChange={(v) => set({ kappa: v })}
              min={0.01}
              max={0.5}
              step={0.01}
            />
            <NumberField
              label="collocation points"
              value={collocation}
              onChange={(v) => set({ collocation: v })}
              min={4}
              max={4096}
              step={1}
              integer
              ladder={[16, 64, 256, 1024]}
            />
            <NumberField
              label="units per hidden layer"
              value={width}
              onChange={(v) => set({ width: v })}
              min={4}
              max={64}
              step={1}
              integer
              ladder={[8, 12, 16, 32]}
            />
            <NumberField
              label="Adam steps"
              value={adamSteps}
              onChange={(v) => set({ adamSteps: v })}
              min={0}
              max={10000}
              step={1}
              integer
              ladder={[300, 500, 2000]}
            />
            <NumberField
              label="Adam learning rate"
              value={rate}
              onChange={(v) => set({ rate: v })}
              min={1e-4}
              max={0.1}
              ladder={[0.001, 0.005, 0.02]}
            />
            <NumberField
              label="L-BFGS steps"
              value={lbfgsSteps}
              onChange={(v) => set({ lbfgsSteps: v })}
              min={0}
              max={5000}
              step={1}
              integer
              ladder={[0, 100, 300, 1000]}
            />
            <NumberField
              label="seed"
              value={seed}
              onChange={(v) => set({ seed: v })}
              min={0}
              max={999}
              step={1}
              integer
            />
          </div>
          <Player controller={playback} stamp={(a) => stepStamp(snapshots[a])} />
        </div>
      }
      readouts={[
        { label: 'step', value: s ? `${s.done}${running ? ', training…' : ''}` : '…' },
        { label: 'relative error', value: s?.error2.length ? `${(100 * (s.error2.at(-1) ?? NaN)).toFixed(3)}%` : '…' },
        { label: 'largest pointwise error', value: view ? view.scale.toExponential(2) : '…' },
        ...(error || s?.error ? [{ label: 'error', value: error ?? s?.error ?? '' }] : []),
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart
          {...panel(PANEL)}
          build={errorMap}
          overlay={
            <DraggableLine
              colour={t.tab2}
              axis="y"
              value={slice}
              onChange={(v) => setSlice(Math.min(1, Math.max(0, v)))}
              min={0}
              max={1}
              step={0.01}
              label="slice"
            />
          }
        />
        <ResponsiveChart {...panel(PANEL)} build={sliceChart} />
      </div>
    </FigureFrame>
  )
}

/**
 * The heat equation solved once for each collocation count in a sweep, in one worker run: the relative error against
 * the exact solution, and the mean squared residual at the collocation points against that on a fine grid.
 */
export function CollocationSweep() {
  const { values, set } = useParams({ kappa: 0.1, adamSteps: 300, lbfgsSteps: 100, seed: 0 })
  const { kappa, adamSteps, lbfgsSteps, seed } = values
  const stages = useMemo(
    () => [
      contentStage<undefined, SweepPoint[]>({
        name: 'sweeping',
        module: 'physics-informed-networks/_shared/pinn-runs',
        fn: 'collocationSweep',
        input: () => ({
          kappa,
          counts: COUNTS,
          options: {
            hidden: [12, 12],
            initialPoints: 50,
            boundaryPoints: 25,
            adamSteps,
            lbfgsSteps,
            seed,
            grid: [41, 21],
            every: 100000,
          },
        }),
      }),
    ],
    [kappa, adamSteps, lbfgsSteps, seed],
  )
  const job = useJob<SweepPoint[]>({ stages, inputs: [kappa, adamSteps, lbfgsSteps, seed] })
  // The last finished sweep stays drawn while the next one runs.
  const [held, setHeld] = useState<SweepPoint[]>([])
  const finished = job.phase === 'done' ? job.result : undefined
  if (finished !== undefined && finished !== held) setHeld(finished)
  const sweep = finished ?? held
  const running = job.phase === 'running'
  const t = useTokens()
  const xs = sweep.map((p) => p.count)
  const errors = sweep.map((p) => p.error)
  const atPoints = sweep.map((p) => Math.max(1e-12, p.atPoints))
  const onGrid = sweep.map((p) => Math.max(1e-12, p.onGrid))

  const errorChart = useCallback(
    (fig: Figure) =>
      cartesian(
        xs.length > 0
          ? [lines([{ name: 'relative error', x: xs, y: errors, colour: t.tab0, width: 2.5, markers: true }])]
          : [],
        {
          figure: fig,
          title: 'error against the count',
          legend: false,
          x: { label: 'collocation points', scale: 'log', limits: [3, 80] },
          y: { label: 'relative error', scale: 'log', limits: decades(errors) },
        },
      ),
    [xs, errors, t],
  )
  const residualChart = useCallback(
    (fig: Figure) =>
      cartesian(
        xs.length > 0
          ? [
              lines([
                { name: 'at the collocation points', x: xs, y: atPoints, colour: t.tab1, markers: true },
                { name: 'on the grid', x: xs, y: onGrid, colour: t.tab0, width: 2.5, markers: true },
              ]),
            ]
          : [],
        {
          figure: fig,
          title: 'residual at the points and between them',
          x: { label: 'collocation points', scale: 'log', limits: [3, 80] },
          y: { label: 'mean squared residual', scale: 'log', limits: decades([...atPoints, ...onGrid]) },
        },
      ),
    [xs, atPoints, onGrid, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="How many collocation points"
      caption={`The heat equation of the figure above, solved by a network with two hidden layers of 12 tanh units for each of ${COUNTS.length} collocation counts from ${COUNTS[0]} to ${COUNTS[COUNTS.length - 1]}, one run after another in the compute worker with the same seed and the same condition points.${running ? ` (Training: ${Math.round(100 * job.progress)}%.)` : ''} Left: the relative $L_2$ error against the exact solution on a $41 \\times 21$ grid; the five runs take about three seconds together. Right: the mean squared residual at the collocation points (the loss the network was trained on) and on the grid. A gap between the two means the network obeys the equation at its points and not between them.`}
      controls={
        <div className="flex flex-wrap gap-3">
          <NumberField
            label="diffusivity $\kappa$"
            value={kappa}
            onChange={(v) => set({ kappa: v })}
            min={0.01}
            max={0.5}
            step={0.01}
          />
          <NumberField
            label="Adam steps"
            value={adamSteps}
            onChange={(v) => set({ adamSteps: v })}
            min={0}
            max={10000}
            step={1}
            integer
            ladder={[300, 500, 2000]}
          />
          <NumberField
            label="L-BFGS steps"
            value={lbfgsSteps}
            onChange={(v) => set({ lbfgsSteps: v })}
            min={0}
            max={5000}
            step={1}
            integer
            ladder={[0, 100, 300, 1000]}
          />
          <NumberField
            label="seed"
            value={seed}
            onChange={(v) => set({ seed: v })}
            min={0}
            max={999}
            step={1}
            integer
          />
        </div>
      }
      readouts={[
        {
          label: 'runs done',
          value: running
            ? `${Math.floor(job.progress * COUNTS.length)} of ${COUNTS.length}, training…`
            : `${sweep.length} of ${COUNTS.length}`,
        },
        ...(job.phase === 'error' ? [{ label: 'error', value: String(job.error) }] : []),
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart {...panel(PANEL)} build={errorChart} />
        <ResponsiveChart {...panel(PANEL)} build={residualChart} />
      </div>
    </FigureFrame>
  )
}
