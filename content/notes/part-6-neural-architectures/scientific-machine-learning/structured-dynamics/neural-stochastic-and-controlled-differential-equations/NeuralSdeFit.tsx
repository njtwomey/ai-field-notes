import { useCallback, useMemo } from 'react'
import { band, cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  alongAxis,
  DraggablePoints,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  SeedInput,
  useJob,
  useParams,
  useTokens,
  useSettled,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import { clamp, joinPaths, pathTo, snap, useLastResult, useTracePlayback } from '../_shared/figure-helpers'
import {
  GRID,
  HORIZON,
  OU_MU,
  OU_THETA,
  type SdeModels,
  type SdeSampleInput,
  type SdeSamples,
  type SdeTrainInput,
} from './neural-sde.stage'

const MEAN_TIMES = Array.from({ length: 101 }, (_, i) => (HORIZON * i) / 100)

/**
 * A neural SDE (drift and diffusion networks) fitted by the Euler-Maruyama likelihood to Ornstein-Uhlenbeck paths,
 * with paths sampled from the fitted model from a draggable start, and the learned drift and diffusion against the truth.
 */
export function NeuralSdeFit() {
  const t = useTokens()
  const { values, set } = useParams({
    sigma: 0.5,
    paths: 16,
    interval: 0.02,
    steps: 300,
    rate: 0.01,
    seed: 1,
    draws: 20,
    sampleSeed: 1,
    start: -1,
  })
  const { sigma, paths, interval, steps, rate, seed, draws, sampleSeed, start } = values

  const train = useJob<SdeModels>({
    inputs: [sigma, paths, interval, steps, rate, seed],
    stages: [
      contentStage<undefined, SdeModels>({
        name: 'fitting drift and diffusion',
        module: 'neural-stochastic-and-controlled-differential-equations/neural-sde',
        fn: 'trainNeuralSde',
        input: (): SdeTrainInput => ({ sigma, paths, interval, steps, rate, seed }),
      }),
    ],
  })
  const models = useLastResult(train.phase === 'done' ? train.result : undefined)

  const settledStart = useSettled(start, 150)
  const sample = useJob<SdeSamples>({
    inputs: [models, settledStart, draws, sampleSeed],
    stages: models
      ? [
          contentStage<undefined, SdeSamples>({
            name: 'sampling paths',
            module: 'neural-stochastic-and-controlled-differential-equations/neural-sde',
            fn: 'sampleNeuralSde',
            input: (): SdeSampleInput => ({
              seed: models.input.seed,
              drift: models.drift,
              diffusion: models.diffusion,
              start: settledStart,
              draws,
              sampleSeed,
            }),
          }),
        ]
      : [],
  })
  const samples = useLastResult(sample.phase === 'done' ? sample.result : undefined)
  const stale = samples === undefined || train.phase === 'running' || samples.input.start !== start
  const fade = stale ? 0.3 : 0.7

  // The true mean and a band of two standard deviations of the process started at x₀.
  const truth = useMemo(() => {
    const mean = MEAN_TIMES.map((s) => OU_MU + (start - OU_MU) * Math.exp(-OU_THETA * s))
    const sd = MEAN_TIMES.map((s) => sigma * Math.sqrt((1 - Math.exp(-2 * OU_THETA * s)) / (2 * OU_THETA)))
    return { mean, lower: mean.map((m, i) => m - 2 * (sd[i] ?? 0)), upper: mean.map((m, i) => m + 2 * (sd[i] ?? 0)) }
  }, [start, sigma])

  const observed = useMemo(
    () => (models ? joinPaths(models.observed.map((y) => ({ x: models.times, y }))) : { x: [], y: [] }),
    [models],
  )
  // Play the fitted SDE's sample paths growing from x₀ along time; a new set of samples returns to t = 0.
  const { playback, index: k, frac, sampleAt } = useTracePlayback(samples?.times.length ?? 0, samples)
  const sampled = useMemo(() => {
    if (!samples) return { x: [], y: [] }
    const times = pathTo(samples.times, k, frac)
    return joinPaths(samples.paths.map((y) => ({ x: times, y: pathTo(y, k, frac) })))
  }, [samples, k, frac])

  const buildPaths = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          band([
            {
              name: 'true $\\pm 2$ sd from $x_0$',
              x: MEAN_TIMES,
              lower: truth.lower,
              upper: truth.upper,
              colour: t.fg,
              opacity: 0.08,
            },
          ]),
          lines([
            { name: 'observed paths', x: observed.x, y: observed.y, colour: t.muted, width: 0.8 },
            { name: 'fitted SDE samples', x: sampled.x, y: sampled.y, colour: t.tab0, width: 0.8, opacity: fade },
            { name: 'true mean from $x_0$', x: MEAN_TIMES, y: truth.mean, colour: t.fg, dash: 'dashed', width: 1.5 },
          ]),
        ],
        {
          figure: fig,
          title: 'paths',
          x: { label: 'time $t$', limits: [0, HORIZON] },
          y: { label: 'state $X$', limits: [-2, 4] },
        },
      ),
    [observed, sampled, truth, fade, t],
  )

  const buildDrift = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'true $\\theta(\\mu - x)$',
              x: GRID,
              y: GRID.map((x) => OU_THETA * (OU_MU - x)),
              colour: t.fg,
              dash: 'dashed',
            },
            ...(models ? [{ name: 'learned $f(x)$', x: GRID, y: models.driftCurve, colour: t.tab0 }] : []),
          ]),
        ],
        {
          figure: fig,
          title: 'drift',
          x: { label: 'state $x$', limits: [-1.5, 3.5] },
          y: { label: '$f(x)$', limits: [-6, 6] },
        },
      ),
    [models, t],
  )

  const buildDiffusion = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'true $\\sigma$', x: GRID, y: GRID.map(() => sigma), colour: t.fg, dash: 'dashed' },
            ...(models ? [{ name: 'learned $g(x)$', x: GRID, y: models.diffusionCurve, colour: t.tab0 }] : []),
          ]),
        ],
        {
          figure: fig,
          title: 'diffusion',
          x: { label: 'state $x$', limits: [-1.5, 3.5] },
          y: { label: '$g(x)$', limits: [0, Math.max(1, 2 * sigma)] },
        },
      ),
    [models, sigma, t],
  )

  const status =
    train.phase === 'running'
      ? `fitting… ${Math.round(100 * train.progress)}%`
      : train.phase === 'error'
        ? `failed: ${String(train.error)}`
        : sample.phase === 'running'
          ? 'sampling…'
          : 'ready'
  const biased = (1 - Math.exp(-OU_THETA * interval)) / interval

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A neural SDE fitted to Ornstein–Uhlenbeck paths"
      caption={`The data (grey) are Ornstein–Uhlenbeck paths $dX = \\theta(\\mu - X)\\, dt + \\sigma\\, dW$ with $\\theta = 2$ and $\\mu = 1$, simulated exactly over $[0, 2]$ from starts spread evenly over $[-1, 3]$ and observed every $\\Delta t$. A drift network $f$ (tanh, two hidden layers of 16) and a diffusion network $g$ (one hidden layer of 16, softplus output) are fitted by Adam to the Euler–Maruyama likelihood, under which each step $X_{k+1} - X_k$ is Gaussian with mean $f(X_k)\\Delta t$ and variance $g(X_k)^2 \\Delta t$. Top: paths drawn from the fitted SDE with Euler–Maruyama against the true mean and a band of two standard deviations of the process from the same start. Play to watch the sampled paths spread from the start into the band. Drag the start point at $t = 0$. Bottom: the learned drift and diffusion against the truth. A coarse $\\Delta t$ biases both down, because the Euler–Maruyama step is not the exact transition.`}
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap items-end gap-3">
            <NumberField
              label="true diffusion $\sigma$"
              value={sigma}
              onChange={(v) => set({ sigma: v })}
              min={0.05}
              max={1.5}
              step={0.05}
            />
            <NumberField
              label="observed paths"
              value={paths}
              onChange={(v) => set({ paths: v })}
              min={2}
              max={32}
              step={1}
              integer
              ladder={[4, 16, 32]}
            />
            <NumberField
              label="observation interval $\Delta t$"
              value={interval}
              onChange={(v) => set({ interval: v })}
              min={0.01}
              max={0.5}
              ladder={[0.02, 0.05, 0.1, 0.2]}
            />
            <NumberField
              label="Adam steps"
              value={steps}
              onChange={(v) => set({ steps: v })}
              min={10}
              max={2000}
              step={1}
              integer
              ladder={[100, 300, 1000]}
            />
            <NumberField
              label="learning rate"
              value={rate}
              onChange={(v) => set({ rate: v })}
              min={0.0005}
              max={0.1}
              ladder={[0.003, 0.01, 0.03]}
            />
            <SeedInput label="data seed" value={seed} onChange={(v) => set({ seed: v })} />
          </div>
          <div className="flex flex-wrap items-end gap-3">
            <NumberField
              label="sampled paths"
              value={draws}
              onChange={(v) => set({ draws: v })}
              min={1}
              max={200}
              step={1}
              integer
              ladder={[5, 20, 50]}
            />
            <SeedInput label="sample seed" value={sampleSeed} onChange={(v) => set({ sampleSeed: v })} />
          </div>
          <Player
            controller={playback}
            stamp={(f) => `$t$ = ${formatNumber((samples?.times[1] ?? 0) * sampleAt(f))}`}
          />
        </div>
      }
      playback={playback}
      readouts={[
        { label: 'status', value: status },
        { label: '$\\theta$ from the learned drift (true 2)', value: models ? formatNumber(models.thetaHat) : '…' },
        { label: 'Euler–Maruyama limit $(1 - e^{-\\theta \\Delta t})/\\Delta t$', value: formatNumber(biased) },
        {
          label: 'mean learned $g$ (true $\\sigma$)',
          value: models
            ? formatNumber(models.diffusionCurve.reduce((s, g) => s + g, 0) / models.diffusionCurve.length)
            : '…',
        },
        { label: 'negative log-likelihood per step', value: models ? formatNumber(models.loss) : '…' },
      ]}
    >
      <div className="flex flex-col gap-4">
        <ResponsiveChart
          aspect={720 / 280}
          build={buildPaths}
          overlay={
            <DraggablePoints
              colour={t.tab1}
              points={[[0, start]]}
              labels={['start x₀']}
              constrain={alongAxis('y', 0)}
              onChange={(pts) => {
                const p = pts[0]
                if (p) set({ start: snap(clamp(p[1], -1.5, 3.5), 0.05) })
              }}
            />
          }
        />
        <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
          <ResponsiveChart aspect={1.3} build={buildDrift} />
          <ResponsiveChart aspect={1.3} build={buildDiffusion} />
        </div>
      </div>
    </FigureFrame>
  )
}
