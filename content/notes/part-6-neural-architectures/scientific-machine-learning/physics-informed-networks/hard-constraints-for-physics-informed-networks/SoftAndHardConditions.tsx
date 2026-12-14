import { useCallback, useMemo, useState } from 'react'
import { cartesian, heatmap, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { divergingRamp, panel, stepStamp } from '../_shared/figure-helpers'
import { heatProblem, pinnVariantRun, type PinnSnapshot } from '../_shared/pinn'
import { pick, rowsOf, useCheckpointPlayback, useSlicedRuns } from '../_shared/useSlicedRuns'

const PANEL = 240
/** Floor of the log axis: a hard-constrained network's misfit is zero up to rounding. */
const FLOOR = 1e-8

type Setup = {
  kappa: number
  collocation: number
  adamSteps: number
  rate: number
  lbfgsSteps: number
  seed: number
}

/**
 * The heat equation solved twice by the same network from the same weights: once with the initial and boundary values
 * as penalty terms, once with them built into the trial function u = sin πx + t(1 − x²)N(x, t).
 */
export function SoftAndHardConditions() {
  const { values, set } = useParams({
    kappa: 0.1,
    collocation: 64,
    adamSteps: 300,
    rate: 0.005,
    lbfgsSteps: 100,
    seed: 0,
  })
  const { kappa, collocation, adamSteps, rate, lbfgsSteps, seed } = values
  const setup = useMemo<Setup>(
    () => ({ kappa, collocation, adamSteps, rate, lbfgsSteps, seed }),
    [kappa, collocation, adamSteps, rate, lbfgsSteps, seed],
  )
  const { snapshots, done } = useSlicedRuns<PinnSnapshot>(setup, () =>
    (['soft', 'hard'] as const).map((constraint) =>
      pinnVariantRun(heatProblem(setup.kappa), {
        constraint,
        hidden: [12, 12],
        collocation: setup.collocation,
        adamSteps: setup.adamSteps,
        learningRate: setup.rate,
        lbfgsSteps: setup.lbfgsSteps,
        seed: setup.seed,
        every: 25,
        grid: [41, 21],
      }),
    ),
  )
  const count = Math.max(0, ...snapshots.map((s) => s.length))
  const playback = useCheckpointPlayback(setup, count)
  const at = playback.frame
  const soft = pick(snapshots[0], at)
  const hard = pick(snapshots[1], at)
  const [slice, setSlice] = useState(0.5)
  const t = useTokens()

  const view = useMemo(() => {
    if (!soft || !hard || !soft.solution) return null
    const nx = soft.xs.length
    const error = (s: PinnSnapshot) => s.prediction.map((v, i) => v - (s.solution?.[i] ?? 0))
    const softError = error(soft)
    const hardError = error(hard)
    const scale = Math.max(1e-6, ...softError.map(Math.abs), ...hardError.map(Math.abs))
    const row = Math.round(slice * (soft.ts.length - 1)) * nx
    const kept = (run: readonly PinnSnapshot[] | undefined) => (run ?? []).slice(0, at + 1)
    const trace = (run: readonly PinnSnapshot[] | undefined, f: (s: PinnSnapshot) => number) =>
      kept(run).map((s) => Math.max(FLOOR, f(s)))
    return {
      xs: soft.xs,
      ts: soft.ts,
      softError: rowsOf(softError, nx),
      hardError: rowsOf(hardError, nx),
      scale,
      exact: soft.solution.slice(row, row + nx),
      softSlice: soft.prediction.slice(row, row + nx),
      hardSlice: hard.prediction.slice(row, row + nx),
      steps: kept(snapshots[0]).map((s) => s.done),
      hardSteps: kept(snapshots[1]).map((s) => s.done),
      softL2: trace(snapshots[0], (s) => s.error2.at(-1) ?? NaN),
      hardL2: trace(snapshots[1], (s) => s.error2.at(-1) ?? NaN),
      softCondition: trace(snapshots[0], (s) => s.conditionError),
      hardCondition: trace(snapshots[1], (s) => s.conditionError),
    }
  }, [soft, hard, slice, snapshots, at])

  const errorMap = useCallback(
    (title: string, z: number[][] | undefined) => (fig: Figure) =>
      cartesian(
        view && z
          ? [
              heatmap(z, {
                x: view.xs,
                y: view.ts,
                ramp: divergingRamp(t),
                centre: 0,
                range: [-view.scale, view.scale],
                label: '$u_\\theta - u$',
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
  const softMap = useMemo(() => errorMap('error, soft conditions', view?.softError), [errorMap, view])
  const hardMap = useMemo(() => errorMap('error, hard conditions', view?.hardError), [errorMap, view])
  const sliceChart = useCallback(
    (fig: Figure) =>
      cartesian(
        view
          ? [
              lines([
                { name: 'exact', x: view.xs, y: view.exact, colour: t.muted, dash: 'dashed' },
                { name: 'soft', x: view.xs, y: view.softSlice, colour: t.tab1 },
                { name: 'hard', x: view.xs, y: view.hardSlice, colour: t.tab0, width: 2.5 },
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
  const errorChart = useCallback(
    (fig: Figure) =>
      cartesian(
        view
          ? [
              lines([
                { name: 'relative error, soft', x: view.steps, y: view.softL2, colour: t.tab1 },
                { name: 'relative error, hard', x: view.hardSteps, y: view.hardL2, colour: t.tab0, width: 2.5 },
                { name: 'misfit, soft', x: view.steps, y: view.softCondition, colour: t.tab1, dash: 'dashed' },
                { name: 'misfit, hard', x: view.hardSteps, y: view.hardCondition, colour: t.tab0, dash: 'dashed' },
              ]),
            ]
          : [],
        {
          figure: fig,
          title: 'error and condition misfit',
          x: { label: 'step', limits: [0, total] },
          y: { label: 'error', scale: 'log', limits: [FLOOR, 10] },
        },
      ),
    [view, total, t],
  )
  const percent = (e?: number) => (e === undefined || !Number.isFinite(e) ? '…' : `${(100 * e).toFixed(2)}%`)
  const handle = (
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
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Penalised against built-in conditions"
      playback={playback}
      caption={`The heat equation $u_t = \\kappa u_{xx}$ on $[-1, 1] \\times [0, 1]$ from $u(x, 0) = \\sin \\pi x$ with $u(\\pm 1, t) = 0$, solved by two networks with two hidden layers of 12 tanh units that start from the same weights. The soft network penalises the misfit to the initial and boundary values next to the residual, both with weight 1. The hard network is $u = \\sin \\pi x + t(1 - x^2) N(x, t)$, which meets the conditions for every weight, and is trained on the residual alone. Training is Adam, then L-BFGS; the player scrubs the checkpoints. Top: the error $u_\\theta - u$ of each network over the domain, on one colour scale. Drag the horizontal line to choose the time of the slice drawn bottom left. Bottom right: the relative $L_2$ error (solid) and the largest misfit to the conditions (dashed) against the step, on a log scale; the hard network's misfit sits at rounding level, drawn at ${FLOOR}.`}
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap gap-3">
            <NumberField
              label="diffusivity $\kappa$"
              value={kappa}
              onChange={(v) => set({ kappa: v })}
              min={0.02}
              max={0.4}
              step={0.02}
            />
            <NumberField
              label="collocation points"
              value={collocation}
              onChange={(v) => set({ collocation: v })}
              min={16}
              max={1024}
              step={1}
              integer
              ladder={[32, 64, 128, 256]}
            />
            <NumberField
              label="Adam steps"
              value={adamSteps}
              onChange={(v) => set({ adamSteps: v })}
              min={0}
              max={5000}
              step={1}
              integer
              ladder={[300, 800, 2000]}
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
              max={2000}
              step={1}
              integer
              ladder={[0, 100, 200, 500]}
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
          <Player controller={playback} stamp={(a) => stepStamp(pick(snapshots[0], a))} />
        </div>
      }
      readouts={[
        { label: 'step', value: soft ? `${soft.done}${done ? '' : ', training…'}` : '…' },
        { label: 'error, soft', value: percent(soft?.error2.at(-1)) },
        { label: 'error, hard', value: percent(hard?.error2.at(-1)) },
        { label: 'condition misfit, soft', value: soft ? formatNumber(soft.conditionError) : '…' },
        { label: 'condition misfit, hard', value: hard ? formatNumber(hard.conditionError) : '…' },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart {...panel(PANEL)} build={softMap} overlay={handle} />
        <ResponsiveChart {...panel(PANEL)} build={hardMap} overlay={handle} />
        <ResponsiveChart {...panel(PANEL)} build={sliceChart} />
        <ResponsiveChart {...panel(PANEL)} build={errorChart} />
      </div>
    </FigureFrame>
  )
}
