import { useCallback, useEffect, useMemo, useState } from 'react'
import palette from '@design/palette.json'
import { cartesian, heatmap, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  usePlayback,
  useParams,
  useTokens,
} from 'omai-render/react'
import { divergingRamp, panel, stepStamp } from '../_shared/figure-helpers'
import type { PinnRunInput } from '../_shared/pinn-runs.stage'
import { rowsOf } from '../_shared/useSlicedRuns'
import { usePinnRun } from '../_shared/useStreamedRun'

const PANEL = 230
const NU = 0.01 / Math.PI

/**
 * A physics-informed network trained on viscous Burgers' equation u_t + uu_x = νu_xx from u(x, 0) = −sin πx with zero
 * ends (the category's `pinnVariantRun` on `burgersProblem`, trained in the stage worker), against the Cole–Hopf
 * exact solution.
 */
export function BurgersPinn() {
  const { values, set } = useParams({
    nu: NU,
    width: 16,
    depth: 2,
    collocation: 256,
    weight: 1,
    adamSteps: 200,
    rate: 0.005,
    lbfgsSteps: 100,
    seed: 0,
  })
  const { nu, width, depth, collocation, weight, adamSteps, rate, lbfgsSteps, seed } = values
  const input = useMemo<PinnRunInput>(
    () => ({
      problem: 'burgers',
      coefficient: nu,
      options: {
        hidden: Array.from({ length: depth }, () => width),
        collocation,
        weights: { initial: weight, boundary: weight },
        adamSteps,
        learningRate: rate,
        lbfgsSteps,
        seed,
        initialPoints: 40,
        boundaryPoints: 20,
        grid: [61, 31],
        every: 50,
      },
    }),
    [nu, width, depth, collocation, weight, adamSteps, rate, lbfgsSteps, seed],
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
  const [slice, setSlice] = useState(0.75)
  const t = useTokens()

  const view = useMemo(() => {
    if (!s || !s.solution) return null
    const nx = s.xs.length
    const solution = s.solution
    const error = s.prediction.map((v, i) => Math.abs(v - solution[i]))
    const row = Math.round(slice * (s.ts.length - 1)) * nx
    const steps = s.loss.map((_, i) => i + 1)
    const floor = (a: readonly number[] | undefined) => (a ?? []).map((v) => Math.max(1e-8, v))
    return {
      xs: s.xs,
      ts: s.ts,
      exact: rowsOf(solution, nx),
      network: rowsOf(s.prediction, nx),
      error: rowsOf(error, nx),
      maxError: Math.max(...error),
      sliceExact: solution.slice(row, row + nx),
      sliceNetwork: s.prediction.slice(row, row + nx),
      steps,
      residualLoss: floor(s.termLoss.residual),
      initialLoss: floor(s.termLoss.initial),
      boundaryLoss: floor(s.termLoss.boundary),
      errorSteps: s.errorSteps,
      error2: floor(s.error2),
    }
  }, [s, slice])

  const map = useCallback(
    (title: string, z: number[][] | undefined, kind: 'field' | 'error', label: string) => (fig: Figure) =>
      cartesian(
        view && z
          ? [
              heatmap(z, {
                x: view.xs,
                y: view.ts,
                label,
                ...(kind === 'field'
                  ? { ramp: divergingRamp(t), centre: 0, range: [-1, 1] as [number, number] }
                  : { ramp: palette.sequential, range: [0, Math.max(1e-6, view.maxError)] as [number, number] }),
              }),
            ]
          : [],
        {
          figure: fig,
          title,
          legend: false,
          x: { label: '$x$', limits: [-1, 1] },
          y: { label: '$t$', limits: [0, 1] },
        },
      ),
    [view, t],
  )
  const exactMap = useMemo(() => map('exact (Cole–Hopf)', view?.exact, 'field', '$u$'), [map, view])
  const networkMap = useMemo(() => map('network', view?.network, 'field', '$u_\\theta$'), [map, view])
  const errorMap = useMemo(() => map('pointwise error', view?.error, 'error', '$|u_\\theta - u|$'), [map, view])
  const sliceChart = useCallback(
    (fig: Figure) =>
      cartesian(
        view
          ? [
              lines([
                { name: 'exact', x: view.xs, y: view.sliceExact, colour: t.muted, dash: 'dashed' },
                { name: 'network', x: view.xs, y: view.sliceNetwork, colour: t.tab0, width: 2.5 },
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
  const total = Math.max(10, adamSteps + lbfgsSteps)
  const lossChart = useCallback(
    (fig: Figure) =>
      cartesian(
        view
          ? [
              lines([
                { name: 'residual', x: view.steps, y: view.residualLoss, colour: t.tab1 },
                { name: 'initial misfit', x: view.steps, y: view.initialLoss, colour: t.tab2 },
                { name: 'boundary misfit', x: view.steps, y: view.boundaryLoss, colour: t.tab2, dash: 'dashed' },
                {
                  name: 'relative $L_2$ error',
                  x: view.errorSteps,
                  y: view.error2,
                  colour: t.tab0,
                  width: 2.5,
                  markers: true,
                },
              ]),
            ]
          : [],
        {
          figure: fig,
          title: 'loss terms and error',
          x: { label: 'step', limits: [0, total] },
          y: { label: 'mean squared value', scale: 'log', limits: [1e-8, 10] },
        },
      ),
    [view, total, t],
  )
  const percent = (e?: number) => (e === undefined || !Number.isFinite(e) ? '…' : `${(100 * e).toFixed(1)}%`)
  const handle = (
    <DraggableLine
      colour={t.tab3}
      axis="y"
      value={slice}
      onChange={(v) => setSlice(Math.min(1, Math.max(0, v)))}
      min={0}
      max={1}
      step={0.01}
      label="slice"
    />
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Burgers' equation and its front"
      playback={playback}
      caption={`Viscous Burgers' equation $u_t + u u_x = \\nu u_{xx}$ on $[-1, 1] \\times [0, 1]$ from $u(x, 0) = -\\sin \\pi x$ with $u(\\pm 1, t) = 0$. A multilayer perceptron of tanh units is trained in the compute worker on the mean squared residual at a scrambled Sobol set of collocation points plus $w$ times the misfits at 40 initial and $2 \\times 20$ boundary points, by Adam, then L-BFGS. The defaults take about six seconds and leave a rough fit; the text quotes longer runs. The player scrubs the snapshots of the finished run.${running ? ` (Training: ${Math.round(100 * progress)}%.)` : ''} Top: the Cole–Hopf exact solution and the network. Middle left: the pointwise error $|u_\\theta - u|$, which concentrates at the front at $x = 0$. Drag the horizontal line on any map to move the time of the slice drawn middle right. Bottom: the mean squared residual, initial misfit and boundary misfit (dashed) against the step, and the relative $L_2$ error at the snapshots (emphasised).`}
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap gap-3">
            <NumberField
              label="viscosity $\nu$"
              value={nu}
              onChange={(v) => set({ nu: v })}
              min={0.001}
              max={0.5}
              ladder={[NU, 0.01, 0.05, 0.1]}
            />
            <NumberField
              label="units per hidden layer"
              value={width}
              onChange={(v) => set({ width: v })}
              min={4}
              max={64}
              step={1}
              integer
              ladder={[16, 20, 40]}
            />
            <NumberField
              label="hidden layers"
              value={depth}
              onChange={(v) => set({ depth: v })}
              min={1}
              max={8}
              step={1}
              integer
              ladder={[2, 3, 5]}
            />
            <NumberField
              label="collocation points"
              value={collocation}
              onChange={(v) => set({ collocation: v })}
              min={64}
              max={8192}
              step={1}
              integer
              ladder={[256, 1024, 4096]}
            />
            <NumberField
              label="condition weight $w$"
              value={weight}
              onChange={(v) => set({ weight: v })}
              min={0.01}
              max={100}
              ladder={[0.1, 1, 10]}
            />
            <NumberField
              label="Adam steps"
              value={adamSteps}
              onChange={(v) => set({ adamSteps: v })}
              min={0}
              max={20000}
              step={1}
              integer
              ladder={[200, 1000, 5000]}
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
              max={10000}
              step={1}
              integer
              ladder={[0, 100, 500, 2000]}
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
        { label: 'relative error', value: percent(s?.error2.at(-1)) },
        { label: 'largest pointwise error', value: view ? view.maxError.toFixed(3) : '…' },
        { label: 'parameters', value: s ? String(s.parameters) : '…' },
        ...(error || s?.error ? [{ label: 'error', value: error ?? s?.error ?? '' }] : []),
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart {...panel(PANEL)} build={exactMap} overlay={handle} />
        <ResponsiveChart {...panel(PANEL)} build={networkMap} overlay={handle} />
        <ResponsiveChart {...panel(PANEL)} build={errorMap} overlay={handle} />
        <ResponsiveChart {...panel(PANEL)} build={sliceChart} />
        <div className="min-w-0 md:col-span-2">
          <ResponsiveChart aspect={720 / PANEL} narrowAspect={350 / PANEL} build={lossChart} />
        </div>
      </div>
    </FigureFrame>
  )
}
