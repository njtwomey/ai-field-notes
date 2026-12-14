import { useCallback, useMemo } from 'react'
import { cartesian, heatmap, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, Player, ResponsiveChart, Toggle, useParams, useTokens } from 'omai-render/react'
import { decades, divergingRamp, panel, stepStamp } from '../_shared/figure-helpers'
import { convectionProblem, pinnVariantRun, type PinnSnapshot, type PinnVariantOptions } from '../_shared/pinn'
import { pick, rowsOf, useCheckpointPlayback, useSlicedRuns } from '../_shared/useSlicedRuns'

const PANEL = 230
const TWO_PI = 2 * Math.PI

type Setup = {
  beta: number
  fourier: boolean
  causal: boolean
  curriculum: boolean
  wide: boolean
  collocation: number
  adamSteps: number
  rate: number
  lbfgsSteps: number
  seed: number
}

/**
 * The convection equation u_t + βu_x = 0 from u(x, 0) = sin x, solved by a physics-informed network as the speed β
 * grows, with Fourier-feature inputs, causal weights in time and a curriculum in β as switchable remedies.
 */
export function ConvectionFailure() {
  const { values, set } = useParams({
    beta: 20,
    fourier: false as boolean,
    causal: false as boolean,
    curriculum: false as boolean,
    wide: false as boolean,
    collocation: 128,
    adamSteps: 300,
    rate: 0.005,
    lbfgsSteps: 100,
    seed: 0,
  })
  const { beta, fourier, causal, curriculum, wide, collocation, adamSteps, rate, lbfgsSteps, seed } = values
  const setup = useMemo<Setup>(
    () => ({ beta, fourier, causal, curriculum, wide, collocation, adamSteps, rate, lbfgsSteps, seed }),
    [beta, fourier, causal, curriculum, wide, collocation, adamSteps, rate, lbfgsSteps, seed],
  )
  const { snapshots, done } = useSlicedRuns<PinnSnapshot>(setup, () => {
    const options: PinnVariantOptions = {
      hidden: setup.wide ? [32, 32] : [16, 16],
      collocation: setup.collocation,
      fourier: setup.fourier ? { count: 16, scale: 2 } : null,
      causal: setup.causal ? { epsilon: 10, bins: 16 } : null,
      curriculum: setup.curriculum ? { name: 'beta', from: 1, steps: Math.round(0.7 * setup.adamSteps) } : null,
      adamSteps: setup.adamSteps,
      learningRate: setup.rate,
      lbfgsSteps: setup.lbfgsSteps,
      seed: setup.seed,
      every: 25,
      grid: [41, 21],
    }
    return [pinnVariantRun(convectionProblem(setup.beta), options)]
  })
  const run = snapshots[0]
  const playback = useCheckpointPlayback(setup, run?.length ?? 0)
  const s = pick(run, playback.frame)
  const t = useTokens()

  const view = useMemo(() => {
    if (!s || !s.solution) return null
    const nx = s.xs.length
    const byTime = rowsOf(s.residual, nx).map((row) => Math.max(1e-8, row.reduce((m, r) => m + r * r, 0) / nx))
    return {
      xs: s.xs,
      ts: s.ts,
      exact: rowsOf(s.solution, nx),
      prediction: rowsOf(s.prediction, nx),
      byTime,
      steps: s.errorSteps,
      error: s.error2.map((e) => Math.max(1e-4, e)),
    }
  }, [s])

  const map = useCallback(
    (title: string, z: number[][] | undefined, label: string) => (fig: Figure) =>
      cartesian(
        view && z
          ? [heatmap(z, { x: view.xs, y: view.ts, ramp: divergingRamp(t), centre: 0, range: [-1.2, 1.2], label })]
          : [],
        {
          figure: fig,
          title,
          legend: false,
          x: { label: '$x$', limits: [0, TWO_PI] },
          y: { label: '$t$', limits: [0, 1] },
        },
      ),
    [view, t],
  )
  const exactMap = useMemo(() => map('exact $u(x, t)$', view?.exact, '$u$'), [map, view])
  const networkMap = useMemo(() => map('network $u_\\theta(x, t)$', view?.prediction, '$u_\\theta$'), [map, view])
  const errorChart = useCallback(
    (fig: Figure) =>
      cartesian(
        view ? [lines([{ name: 'relative error', x: view.steps, y: view.error, colour: t.tab0, width: 2.5 }])] : [],
        {
          figure: fig,
          title: 'error against the exact solution',
          legend: false,
          x: { label: 'step', limits: [0, Math.max(10, adamSteps + lbfgsSteps)] },
          y: { label: 'relative error', scale: 'log', limits: [1e-4, 10] },
        },
      ),
    [view, adamSteps, lbfgsSteps, t],
  )
  const residualChart = useCallback(
    (fig: Figure) =>
      cartesian(view ? [lines([{ name: 'mean squared residual', x: view.ts, y: view.byTime, colour: t.tab0 }])] : [], {
        figure: fig,
        title: 'residual by time',
        legend: false,
        x: { label: '$t$', limits: [0, 1] },
        y: { label: 'mean squared residual', scale: 'log', limits: decades(view?.byTime ?? []) },
      }),
    [view, t],
  )
  const percent = (e?: number) => (e === undefined || !Number.isFinite(e) ? '…' : `${(100 * e).toFixed(1)}%`)

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Convection breaks a physics-informed network"
      playback={playback}
      caption={`The convection equation $u_t + \\beta u_x = 0$ on $[0, 2\\pi] \\times [0, 1]$ from $u(x, 0) = \\sin x$, with the exact end values, whose solution $\\sin(x - \\beta t)$ is the initial wave moved at speed $\\beta$. A network with two hidden layers of 16 tanh units (32 with the wide switch) is trained on the collocation points by Adam, then L-BFGS; the defaults take about four seconds, and the longer settings quoted in the text (wide, 256 points, 1000 Adam and 300 L-BFGS steps) about twenty-five seconds. Move $\\beta$ to see the network fail as the wave crosses the domain more often. The player scrubs the checkpoints. The switches add 16 random Fourier features of scale 2 to the inputs, causal weights $\\exp(-10 \\cdot \\text{residual loss of the earlier time bins})$ over 16 bins, or a curriculum that raises $\\beta$ from 1 over the first 70% of the Adam steps. Top: the exact solution and the network, on one colour scale. Bottom left: the relative $L_2$ error against the step. Bottom right: the network's mean squared residual at each time on the grid.`}
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap gap-3">
            <NumberField
              label="speed $\beta$"
              value={beta}
              onChange={(v) => set({ beta: v })}
              min={1}
              max={50}
              step={1}
              integer
            />
            <Toggle label="Fourier-feature inputs" value={fourier} onChange={(v) => set({ fourier: v })} />
            <Toggle label="causal weights in time" value={causal} onChange={(v) => set({ causal: v })} />
            <Toggle label="curriculum in $\beta$" value={curriculum} onChange={(v) => set({ curriculum: v })} />
            <Toggle label="wide network (32 units)" value={wide} onChange={(v) => set({ wide: v })} />
            <NumberField
              label="collocation points"
              value={collocation}
              onChange={(v) => set({ collocation: v })}
              min={32}
              max={2048}
              step={1}
              integer
              ladder={[128, 256, 512]}
            />
            <NumberField
              label="Adam steps"
              value={adamSteps}
              onChange={(v) => set({ adamSteps: v })}
              min={0}
              max={10000}
              step={1}
              integer
              ladder={[300, 1000, 3000]}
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
          <Player controller={playback} stamp={(a) => stepStamp(pick(run, a))} />
        </div>
      }
      readouts={[
        { label: 'step', value: s ? `${s.done}${done ? '' : ', training…'}` : '…' },
        { label: 'relative error', value: percent(s?.error2.at(-1)) },
        { label: 'loss', value: s ? (s.loss.at(-1) ?? NaN).toExponential(2) : '…' },
        { label: 'smallest causal weight', value: s?.causalWeights ? Math.min(...s.causalWeights).toFixed(3) : 'off' },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart {...panel(PANEL)} build={exactMap} />
        <ResponsiveChart {...panel(PANEL)} build={networkMap} />
        <ResponsiveChart {...panel(PANEL)} build={errorChart} />
        <ResponsiveChart {...panel(PANEL)} build={residualChart} />
      </div>
    </FigureFrame>
  )
}
