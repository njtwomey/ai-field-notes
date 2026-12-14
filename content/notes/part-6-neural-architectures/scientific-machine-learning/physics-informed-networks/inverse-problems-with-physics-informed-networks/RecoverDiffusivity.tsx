import { useCallback, useEffect, useMemo, useState } from 'react'
import { cartesian, heatmap, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  Toggle,
  useParams,
  useTokens,
} from 'omai-render/react'
import { Generator, keyFromPath } from 'omai-engine/random'
import { toFlat } from 'omai-engine/tensor'
import { divergingRamp, panel, stepStamp } from '../_shared/figure-helpers'
import { heatProblem, pinnVariantRun, type PinnSnapshot } from '../_shared/pinn'
import { pick, rowsOf, useCheckpointPlayback, useSlicedRuns } from '../_shared/useSlicedRuns'

const PANEL = 230
const KAPPA = 0.1

type Setup = {
  observations: number
  noise: number
  window: number
  guess: number
  initialKnown: boolean
  adamSteps: number
  rate: number
  lbfgsSteps: number
  seed: number
}

/** Noisy observations of the heat equation's solution at uniform random points of [−1, 1] × [0, window]. */
function observe(s: Setup) {
  const exact = heatProblem(KAPPA).solution
  const r = new Generator(keyFromPath(0, 'inverse-heat', s.seed))
  const x = toFlat(r.uniform([s.observations], -1, 1))
  const t = toFlat(r.uniform([s.observations], 0, s.window))
  const e = toFlat(r.normal([s.observations], 0, s.noise))
  return { x, t, y: x.map((xi, i) => (exact ? exact(xi, t[i]) : 0) + e[i]) }
}

/**
 * The diffusivity κ of the heat equation u_t = κu_xx recovered by a physics-informed network from noisy observations:
 * κ is a trainable parameter next to the weights, and the loss is the residual plus the misfits to the conditions and
 * to the data.
 */
export function RecoverDiffusivity() {
  const { values, set } = useParams({
    observations: 50,
    noise: 0.01,
    window: 1,
    guess: 0.5,
    initialKnown: true as boolean,
    adamSteps: 300,
    rate: 0.01,
    lbfgsSteps: 200,
    seed: 10,
  })
  const { observations, noise, window: dataWindow, guess, initialKnown, adamSteps, rate, lbfgsSteps, seed } = values
  const setup = useMemo<Setup>(
    () => ({ observations, noise, window: dataWindow, guess, initialKnown, adamSteps, rate, lbfgsSteps, seed }),
    [observations, noise, dataWindow, guess, initialKnown, adamSteps, rate, lbfgsSteps, seed],
  )
  const data = useMemo(() => observe(setup), [setup])
  const { snapshots, done } = useSlicedRuns<PinnSnapshot>(setup, () => [
    pinnVariantRun(heatProblem(KAPPA), {
      hidden: [12, 12],
      collocation: 64,
      trainable: { kappa: setup.guess },
      data,
      drop: setup.initialKnown ? [] : ['initial'],
      adamSteps: setup.adamSteps,
      learningRate: setup.rate,
      lbfgsSteps: setup.lbfgsSteps,
      every: 25,
      grid: [41, 21],
    }),
  ])
  const run = snapshots[0]
  const playback = useCheckpointPlayback(setup, run?.length ?? 0)
  const s = pick(run, playback.frame)
  // The end of the data window follows the pointer while dragged and redraws the data once the drag rests.
  const [draft, setDraft] = useState<number | null>(null)
  useEffect(() => {
    if (draft === null) return
    const timer = setTimeout(() => {
      set({ window: draft })
      setDraft(null)
    }, 250)
    return () => clearTimeout(timer)
  }, [draft, set])
  const end = draft ?? dataWindow
  const t = useTokens()

  const view = useMemo(() => {
    if (!s || !s.solution) return null
    const nx = s.xs.length
    const last = s.prediction.length - nx
    const kappa = s.coefficients.kappa ?? []
    return {
      xs: s.xs,
      ts: s.ts,
      exact: rowsOf(s.solution, nx),
      steps: kappa.map((_, i) => i + 1),
      kappa,
      errorSteps: s.errorSteps,
      error: s.error2.map((e) => Math.max(1e-4, e)),
      finalExact: s.solution.slice(last),
      finalNetwork: s.prediction.slice(last),
    }
  }, [s])

  const total = Math.max(10, adamSteps + lbfgsSteps)
  const fieldChart = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          ...(view
            ? [
                heatmap(view.exact, {
                  x: view.xs,
                  y: view.ts,
                  ramp: divergingRamp(t),
                  centre: 0,
                  range: [-1, 1],
                  label: 'u',
                }),
              ]
            : []),
          ...(data.x.length > 0
            ? [points([{ name: 'observations', x: data.x, y: data.t, colour: t.tab2, size: 5 }])]
            : []),
        ],
        {
          figure: fig,
          title: 'exact solution and observations',
          legend: false,
          x: { label: '$x$', limits: [-1, 1] },
          y: { label: '$t$', limits: [0, 1] },
        },
      ),
    [view, data, t],
  )
  const kappaChart = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'true $\\kappa$', x: [0, total], y: [KAPPA, KAPPA], colour: t.muted, dash: 'dashed' },
            ...(view && view.kappa.length > 0
              ? [{ name: 'estimate', x: view.steps, y: view.kappa, colour: t.tab0, width: 2.5 }]
              : []),
          ]),
        ],
        {
          figure: fig,
          title: 'estimate of $\\kappa$',
          x: { label: 'step', limits: [0, total] },
          y: { label: '$\\kappa$', scale: 'log', limits: [0.01, 10] },
        },
      ),
    [view, total, t],
  )
  const errorChart = useCallback(
    (fig: Figure) =>
      cartesian(view ? [lines([{ name: 'relative error', x: view.errorSteps, y: view.error, colour: t.tab0 }])] : [], {
        figure: fig,
        title: 'error of the solution',
        legend: false,
        x: { label: 'step', limits: [0, total] },
        y: { label: 'relative error', scale: 'log', limits: [1e-4, 10] },
      }),
    [view, total, t],
  )
  const finalChart = useCallback(
    (fig: Figure) =>
      cartesian(
        view
          ? [
              lines([
                { name: 'exact', x: view.xs, y: view.finalExact, colour: t.muted, dash: 'dashed' },
                { name: 'network', x: view.xs, y: view.finalNetwork, colour: t.tab0, width: 2.5 },
              ]),
            ]
          : [],
        {
          figure: fig,
          title: 'at $t = 1$',
          x: { label: '$x$', limits: [-1, 1] },
          y: { label: '$u(x, 1)$', limits: [-0.6, 0.6] },
        },
      ),
    [view, t],
  )
  const estimate = s?.coefficients.kappa?.at(-1)

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Fitting a coefficient with the solution"
      playback={playback}
      caption={`The heat equation $u_t = \\kappa u_{xx}$ on $[-1, 1] \\times [0, 1]$ with $u(x, 0) = \\sin \\pi x$ and zero ends, true $\\kappa$ = ${KAPPA}. The observations are the exact solution plus Gaussian noise of standard deviation $\\sigma$ at uniform random points with $t$ up to the data window. A network with two hidden layers of 12 tanh units and the coefficient $\\kappa = \\exp(s)$, with $s$ trainable, minimise the mean squared residual at 64 collocation points plus the misfits to the conditions and to the observations, by Adam, then L-BFGS. Drag the horizontal line top left to shorten or lengthen the data window. Switch off the initial profile to make the observations carry it. Top right: the estimate of $\\kappa$ against the step, on a log scale, with the true value dashed. Bottom left: the network's relative $L_2$ error against the exact solution. Bottom right: the solution and the network at $t = 1$, where a wrong $\\kappa$ shows as a wrong amplitude.`}
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap gap-3">
            <NumberField
              label="observations"
              value={observations}
              onChange={(v) => set({ observations: v })}
              min={2}
              max={1000}
              step={1}
              integer
              ladder={[10, 50, 200]}
            />
            <NumberField
              label="noise $\sigma$"
              value={noise}
              onChange={(v) => set({ noise: v })}
              min={0}
              max={1}
              ladder={[0, 0.01, 0.1, 0.3]}
            />
            <NumberField
              label="data up to $t$"
              value={dataWindow}
              onChange={(v) => set({ window: v })}
              min={0.01}
              max={1}
              ladder={[0.05, 0.3, 1]}
            />
            <NumberField
              label="starting $\kappa$"
              value={guess}
              onChange={(v) => set({ guess: v })}
              min={0.001}
              max={10}
              ladder={[0.02, 0.5, 2]}
            />
            <Toggle label="initial profile known" value={initialKnown} onChange={(v) => set({ initialKnown: v })} />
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
              ladder={[0.001, 0.005, 0.01, 0.02]}
            />
            <NumberField
              label="L-BFGS steps"
              value={lbfgsSteps}
              onChange={(v) => set({ lbfgsSteps: v })}
              min={0}
              max={2000}
              step={1}
              integer
              ladder={[0, 200, 300, 1000]}
            />
            <NumberField
              label="seed of the observations"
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
        { label: 'estimated $\\kappa$', value: estimate === undefined ? '…' : estimate.toFixed(4) },
        {
          label: 'relative error of $\\kappa$',
          value: estimate === undefined ? '…' : `${((100 * Math.abs(estimate - KAPPA)) / KAPPA).toFixed(1)}%`,
        },
        {
          label: 'error of the solution',
          value: s?.error2.length ? `${(100 * (s.error2.at(-1) ?? NaN)).toFixed(2)}%` : '…',
        },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart
          {...panel(PANEL)}
          build={fieldChart}
          overlay={
            <DraggableLine
              colour={t.tab1}
              axis="y"
              value={end}
              onChange={(v) => setDraft(Math.min(1, Math.max(0.01, Math.round(v * 100) / 100)))}
              min={0.01}
              max={1}
              step={0.01}
              label="data up to"
            />
          }
        />
        <ResponsiveChart {...panel(PANEL)} build={kappaChart} />
        <ResponsiveChart {...panel(PANEL)} build={errorChart} />
        <ResponsiveChart {...panel(PANEL)} build={finalChart} />
      </div>
    </FigureFrame>
  )
}
