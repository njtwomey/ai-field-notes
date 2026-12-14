import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, Player, ResponsiveChart, Toggle, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { decades, panel, stepStamp } from '../_shared/figure-helpers'
import { layerProblem, pinnVariantRun, type PinnSnapshot } from '../_shared/pinn'
import { pick, useCheckpointPlayback, useSlicedRuns } from '../_shared/useSlicedRuns'

const PANEL = 240

type Setup = {
  width: number
  collocation: number
  boundaryWeight: number
  balance: boolean
  resample: boolean
  adamSteps: number
  rate: number
  lbfgsSteps: number
  seed: number
}

/**
 * A steep interior layer, −u″ = f with u = tanh((x − ½)/ε), solved by a plain physics-informed network and by the same
 * network with gradient-norm loss weights and residual-based resampling of the collocation points, each switchable.
 */
export function BalancingAndResampling() {
  const { values, set } = useParams({
    width: 0.01,
    collocation: 24,
    boundaryWeight: 1,
    balance: true as boolean,
    resample: true as boolean,
    adamSteps: 800,
    rate: 0.005,
    lbfgsSteps: 100,
    seed: 0,
  })
  const { width, collocation, boundaryWeight, balance, resample, adamSteps, rate, lbfgsSteps, seed } = values
  const setup = useMemo<Setup>(
    () => ({ width, collocation, boundaryWeight, balance, resample, adamSteps, rate, lbfgsSteps, seed }),
    [width, collocation, boundaryWeight, balance, resample, adamSteps, rate, lbfgsSteps, seed],
  )
  const { snapshots, done } = useSlicedRuns<PinnSnapshot>(setup, () =>
    [true, false].map((plainRun) =>
      pinnVariantRun(layerProblem(setup.width), {
        hidden: [20, 20],
        collocation: setup.collocation,
        weights: { boundary: setup.boundaryWeight },
        balancing: !plainRun && setup.balance ? 'gradient-norm' : 'fixed',
        balanceEvery: 50,
        // Uncapped gradient-norm weights, as when the note's numbers were measured.
        maxWeight: Infinity,
        sampling: !plainRun && setup.resample ? 'residual-adaptive' : 'fixed',
        resampleEvery: 100,
        adamSteps: setup.adamSteps,
        learningRate: setup.rate,
        lbfgsSteps: setup.lbfgsSteps,
        seed: setup.seed,
        every: 50,
        grid: [101, 1],
        measureGradients: true,
      }),
    ),
  )
  const count = Math.max(0, ...snapshots.map((s) => s.length))
  const playback = useCheckpointPlayback(setup, count)
  const plain = pick(snapshots[0], playback.frame)
  const tuned = pick(snapshots[1], playback.frame)
  const t = useTokens()

  const view = useMemo(() => {
    if (!plain || !tuned || !plain.solution) return null
    const floor = (v: number) => Math.max(1e-6, v)
    const norms = (s: PinnSnapshot, term: 'residual' | 'boundary') => s.gradientNorms[term] ?? []
    const tunedWeights = tuned.weights.boundary ?? []
    return {
      xs: plain.xs,
      exact: plain.solution,
      plain: plain.prediction,
      tuned: tuned.prediction,
      plainPoints: plain.collocation,
      tunedPoints: tuned.collocation,
      plainSteps: plain.errorSteps,
      plainError: plain.error2.map(floor),
      tunedSteps: tuned.errorSteps,
      tunedError: tuned.error2.map(floor),
      gradSteps: plain.gradientSteps,
      plainResidual: norms(plain, 'residual').map(floor),
      plainBoundary: norms(plain, 'boundary').map(floor),
      tunedResidual: norms(tuned, 'residual').map(floor),
      tunedBoundary: norms(tuned, 'boundary').map((v, i) =>
        floor(v * (tunedWeights[Math.max(0, tuned.gradientSteps[i] - 1)] ?? 1)),
      ),
      weightSteps: tunedWeights.map((_, i) => i + 1),
      weight: tunedWeights.map(floor),
    }
  }, [plain, tuned])

  const total = Math.max(10, adamSteps + lbfgsSteps)
  const label = [balance && 'gradient-norm weights', resample && 'resampling'].filter(Boolean).join(' + ') || 'plain'
  const solutionChart = useCallback(
    (fig: Figure) =>
      cartesian(
        view
          ? [
              lines([
                { name: 'exact', x: view.xs, y: view.exact, colour: t.muted, dash: 'dashed' },
                { name: 'plain', x: view.xs, y: view.plain, colour: t.tab1 },
                { name: label, x: view.xs, y: view.tuned, colour: t.tab0, width: 2.5 },
              ]),
              ...(view.plainPoints.length > 0
                ? [
                    points([
                      {
                        name: 'points, plain',
                        x: view.plainPoints,
                        y: view.plainPoints.map(() => -1.2),
                        colour: t.tab1,
                        size: 3,
                      },
                    ]),
                  ]
                : []),
              ...(view.tunedPoints.length > 0
                ? [
                    points([
                      {
                        name: `points, ${label}`,
                        x: view.tunedPoints,
                        y: view.tunedPoints.map(() => -1.1),
                        colour: t.tab0,
                        size: 3,
                      },
                    ]),
                  ]
                : []),
            ]
          : [],
        {
          figure: fig,
          title: 'solution',
          x: { label: '$x$', limits: [0, 1] },
          y: { label: '$u$', limits: [-1.3, 1.3] },
        },
      ),
    [view, label, t],
  )
  const errorChart = useCallback(
    (fig: Figure) =>
      cartesian(
        view
          ? [
              lines([
                { name: 'plain', x: view.plainSteps, y: view.plainError, colour: t.tab1 },
                { name: label, x: view.tunedSteps, y: view.tunedError, colour: t.tab0, width: 2.5 },
              ]),
            ]
          : [],
        {
          figure: fig,
          title: 'error against the exact solution',
          x: { label: 'step', limits: [0, total] },
          y: { label: 'relative error', scale: 'log', limits: [1e-4, 10] },
        },
      ),
    [view, label, total, t],
  )
  const gradientChart = useCallback(
    (fig: Figure) =>
      cartesian(
        view && view.gradSteps.length > 0
          ? [
              lines([
                { name: 'residual, plain', x: view.gradSteps, y: view.plainResidual, colour: t.tab1 },
                { name: 'boundary, plain', x: view.gradSteps, y: view.plainBoundary, colour: t.tab1, dash: 'dashed' },
                { name: `residual, ${label}`, x: view.gradSteps, y: view.tunedResidual, colour: t.tab0 },
                {
                  name: `weighted boundary, ${label}`,
                  x: view.gradSteps,
                  y: view.tunedBoundary,
                  colour: t.tab0,
                  dash: 'dashed',
                },
              ]),
            ]
          : [],
        {
          figure: fig,
          title: 'gradient norms of the terms',
          x: { label: 'step', limits: [0, total] },
          y: {
            label: 'gradient norm',
            scale: 'log',
            limits: decades(
              view ? [...view.plainResidual, ...view.plainBoundary, ...view.tunedResidual, ...view.tunedBoundary] : [],
            ),
          },
        },
      ),
    [view, label, total, t],
  )
  const weightChart = useCallback(
    (fig: Figure) =>
      cartesian(
        view && view.weight.length > 0
          ? [
              lines([
                { name: `$\\lambda_b$, ${label}`, x: view.weightSteps, y: view.weight, colour: t.tab0, width: 2.5 },
              ]),
            ]
          : [],
        {
          figure: fig,
          title: 'boundary weight',
          legend: false,
          x: { label: 'step', limits: [0, total] },
          y: { label: 'boundary weight $\\lambda_b$', scale: 'log', limits: decades(view?.weight ?? [], [0.1, 10]) },
        },
      ),
    [view, label, total, t],
  )
  const percent = (e?: number) => (e === undefined || !Number.isFinite(e) ? '…' : `${(100 * e).toFixed(1)}%`)
  const near = (xs: readonly number[]) => xs.filter((x) => Math.abs(x - 0.5) < 2 * width).length

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Two fixes for one hard problem"
      playback={playback}
      caption={`Poisson's equation $-u'' = f$ on $[0, 1]$ with exact solution $u = \\tanh((x - \\tfrac{1}{2})/\\varepsilon)$, a layer of width about $\\varepsilon$ at the centre, and its two end values. Two networks with two hidden layers of 20 tanh units start from the same weights. The plain network (orange) keeps the residual weight 1, the boundary weight $\\lambda_b$ and a fixed scrambled Sobol set of collocation points. The other (blue, "${label}") sets every weight to (sum of the terms' gradient norms) / (its own gradient norm), averaged with factor 0.9, every 50 Adam steps, and every 100 steps redraws the collocation points from a pool ten times larger with probability proportional to $|r|/\\mathrm{mean}|r| + 1$. Training is Adam, then L-BFGS with the weights and points frozen. Top left: the solutions and each run's collocation points (ticks at the bottom). Top right: the relative $L_2$ error. Bottom left: the gradient norms of the residual term (solid) and of the weighted boundary term (dashed). Bottom right: the balanced run's boundary weight.`}
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap gap-3">
            <NumberField
              label="layer width $\varepsilon$"
              value={width}
              onChange={(v) => set({ width: v })}
              min={0.005}
              max={0.2}
              ladder={[0.01, 0.02, 0.05, 0.1]}
            />
            <NumberField
              label="collocation points"
              value={collocation}
              onChange={(v) => set({ collocation: v })}
              min={8}
              max={512}
              step={1}
              integer
              ladder={[16, 24, 64, 256]}
            />
            <NumberField
              label="boundary weight $\lambda_b$"
              value={boundaryWeight}
              onChange={(v) => set({ boundaryWeight: v })}
              min={0.01}
              max={1e6}
              ladder={[1, 100, 10000]}
            />
            <Toggle label="balance by gradient norms" value={balance} onChange={(v) => set({ balance: v })} />
            <Toggle
              label="resample where the residual is large"
              value={resample}
              onChange={(v) => set({ resample: v })}
            />
            <NumberField
              label="Adam steps"
              value={adamSteps}
              onChange={(v) => set({ adamSteps: v })}
              min={0}
              max={10000}
              step={1}
              integer
              ladder={[800, 2000, 5000]}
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
          <Player controller={playback} stamp={(a) => stepStamp(pick(snapshots[0], a))} />
        </div>
      }
      readouts={[
        { label: 'step', value: plain ? `${plain.done}${done ? '' : ', training…'}` : '…' },
        { label: 'error, plain', value: percent(plain?.error2.at(-1)) },
        { label: `error, ${label}`, value: percent(tuned?.error2.at(-1)) },
        { label: 'boundary misfit, plain', value: plain ? formatNumber(plain.conditionError) : '…' },
        { label: `boundary misfit, ${label}`, value: tuned ? formatNumber(tuned.conditionError) : '…' },
        {
          label: 'points within $2\\varepsilon$ of the layer',
          value: view ? `${near(view.plainPoints)} and ${near(view.tunedPoints)}` : '…',
        },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart {...panel(PANEL)} build={solutionChart} />
        <ResponsiveChart {...panel(PANEL)} build={errorChart} />
        <ResponsiveChart {...panel(PANEL)} build={gradientChart} />
        <ResponsiveChart {...panel(PANEL)} build={weightChart} />
      </div>
    </FigureFrame>
  )
}
