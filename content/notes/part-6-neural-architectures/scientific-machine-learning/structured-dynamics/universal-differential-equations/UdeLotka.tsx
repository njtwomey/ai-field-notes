import { useCallback, useMemo } from 'react'
import { band, cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  SeedInput,
  useJob,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import { useLastResult, useTracePlayback } from '../_shared/figure-helpers'
import { LV_TERMS, recoverMissing, ROLL_TIMES, rolloutRecovered, TRAIN_TIMES } from '../_shared/lotka-volterra'
import type { UdeModels, UdeTrainInput } from './ude.stage'

const column = (rows: readonly (readonly number[])[], j: number) => rows.map((r) => r[j] ?? Number.NaN)
const term = (row: readonly number[]) => {
  const parts = row.flatMap((c, k) => (c === 0 ? [] : [`${formatNumber(c)} ${LV_TERMS[k] ?? ''}`]))
  return parts.length === 0 ? '0' : parts.join(' + ').replace(/\+ -/g, '− ')
}

/**
 * Lotka-Volterra from noisy observations on [0, 3]: a neural ODE, a universal differential equation (known growth
 * and decay plus a network), and the UDE's network turned into an equation by sparse regression, all extrapolated
 * to t = 10.
 */
export function UdeLotka() {
  const t = useTokens()
  const { values, set } = useParams({ noise: 0.01, steps: 300, lbfgs: 300, rate: 0.01, seed: 1, threshold: 0.1 })
  const { noise, steps, lbfgs, rate, seed, threshold } = values

  const train = useJob<UdeModels>({
    inputs: [noise, steps, lbfgs, rate, seed],
    stages: [
      contentStage<undefined, UdeModels>({
        name: 'fitting the neural ODE and the UDE',
        module: 'universal-differential-equations/ude',
        fn: 'trainUde',
        input: (): UdeTrainInput => ({ noise, steps, lbfgs, rate, seed }),
      }),
    ],
  })
  const models = useLastResult(train.phase === 'done' ? train.result : undefined)
  const recovered = useMemo(
    () => (models ? recoverMissing(models.smoothed, models.learnedMissing, threshold) : undefined),
    [models, threshold],
  )
  const symbolic = useMemo(() => (recovered ? rolloutRecovered(recovered) : undefined), [recovered])
  // Play the four rollouts along time to t = 10; a new fit or threshold returns to t = 0.
  const { playback, index: k, sampleAt } = useTracePlayback(ROLL_TIMES.length, symbolic)
  // Prey and predator columns of each rollout, in legend order.
  const paths = useMemo(
    () =>
      models && symbolic
        ? [models.truth, models.node, models.ude, symbolic].map((rows) => ({ x: column(rows, 0), y: column(rows, 1) }))
        : [],
    [models, symbolic],
  )

  const curves = useCallback(
    (j: number) => {
      const styles = [
        { name: 'truth', colour: t.fg, dash: 'dashed' as const, width: 1.5 },
        { name: 'neural ODE', colour: t.tab1 },
        { name: 'UDE', colour: t.tab2 },
        { name: 'UDE + sparse regression', colour: t.tab0, width: 2 },
      ]
      return paths.map((path, i) => ({
        ...styles[i],
        x: ROLL_TIMES.slice(0, k + 1),
        y: (j === 0 ? path.x : path.y).slice(0, k + 1),
      }))
    },
    [paths, k, t],
  )

  const buildSeries = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          band([{ x: [0, 3], lower: [0, 0], upper: [12, 12], colour: t.muted, opacity: 0.12 }]),
          ...(models
            ? [points([{ name: 'observations', x: TRAIN_TIMES, y: column(models.observed, 0), colour: t.fg, size: 4 }])]
            : []),
          lines(curves(0)),
        ],
        {
          figure: fig,
          title: 'prey $x(t)$; training window shaded',
          x: { label: 'time $t$', limits: [0, 10] },
          y: { label: 'prey $x$', limits: [0, 12] },
        },
      ),
    [models, curves, t],
  )

  const buildPhase = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            ...paths.map((path, i) => ({ x: path.x, y: path.y, colour: curves(0)[i]?.colour, width: 1, opacity: 0.2 })),
            ...curves(0).map((c, i) => ({ ...c, x: c.y, y: curves(1)[i]?.y ?? [] })),
          ]),
          ...(paths.length > 0
            ? [
                points(
                  paths
                    .map((path, i) => ({ x: [path.x[k]], y: [path.y[k]], colour: curves(0)[i]?.colour, size: 9 }))
                    .filter((h) => Number.isFinite(h.x[0]) && Number.isFinite(h.y[0])),
                ),
              ]
            : []),
        ],
        {
          figure: fig,
          title: 'phase plane',
          legend: false,
          x: { label: 'prey $x$', limits: [0, 12] },
          y: { label: 'predator $y$', limits: [0, 8] },
        },
      ),
    [paths, curves, k],
  )

  const buildMissing = useCallback(
    (fig: Figure) =>
      cartesian(
        models
          ? [
              lines([
                {
                  name: 'true $-\\beta xy$',
                  x: TRAIN_TIMES,
                  y: column(models.trueMissing, 0),
                  colour: t.fg,
                  dash: 'dashed',
                },
                {
                  name: 'true $\\gamma xy$',
                  x: TRAIN_TIMES,
                  y: column(models.trueMissing, 1),
                  colour: t.fg,
                  dash: 'dotted',
                },
                { name: 'network, prey', x: TRAIN_TIMES, y: column(models.learnedMissing, 0), colour: t.tab2 },
                {
                  name: 'network, predator',
                  x: TRAIN_TIMES,
                  y: column(models.learnedMissing, 1),
                  colour: t.tab2,
                  dash: 'dotted',
                },
              ]),
            ]
          : [],
        {
          figure: fig,
          title: 'missing terms on the training window',
          x: { label: 'time $t$', limits: [0, 3] },
          y: { label: 'term value', limits: [-2.5, 2.5] },
        },
      ),
    [models, t],
  )

  const status =
    train.phase === 'running'
      ? `fitting… ${Math.round(100 * train.progress)}%`
      : train.phase === 'error'
        ? `failed: ${String(train.error)}`
        : 'ready'

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A universal differential equation for predator and prey"
      caption={`Lotka–Volterra dynamics $dx/dt = 1.3x - 0.9xy$, $dy/dt = 0.8xy - 1.8y$ are observed every 0.1 on $[0, 3]$ (shaded), with Gaussian noise whose standard deviation is the given fraction of each state's mean size. The observations are smoothed with a cubic smoothing spline chosen by cross-validation, whose derivative gives the targets. The neural ODE fits a tanh network with two hidden layers of 16 units to the whole field. The UDE knows the growth $1.3x$ and the decay $-1.8y$ and fits the same network to the rest. Sparse regression (STLSQ with threshold $\\lambda$ on the terms $x$, $y$, $x^2$, $xy$, $y^2$) turns the UDE's network into a formula, readable below. All three are integrated with RK4 to $t = 10$; play to watch them unfold in time (dots in the phase plane mark the current states, over the full paths drawn faint). Bottom right: the network's output on the training window against the true interaction terms.`}
      controls={
        <div className="flex flex-wrap items-end gap-3">
          <NumberField
            label="noise (fraction of mean)"
            value={noise}
            onChange={(v) => set({ noise: v })}
            min={0}
            max={0.2}
            step={0.005}
            ladder={[0, 0.01, 0.02, 0.05]}
          />
          <NumberField
            label="Adam steps"
            value={steps}
            onChange={(v) => set({ steps: v })}
            min={0}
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
          <NumberField
            label="L-BFGS steps"
            value={lbfgs}
            onChange={(v) => set({ lbfgs: v })}
            min={0}
            max={2000}
            step={1}
            integer
            ladder={[100, 300, 1000]}
          />
          <SeedInput value={seed} onChange={(v) => set({ seed: v })} />
          <NumberField
            label="sparsity threshold $\lambda$"
            value={threshold}
            onChange={(v) => set({ threshold: v })}
            min={0.001}
            max={2}
            ladder={[0.01, 0.05, 0.1, 0.3]}
          />
          <Player controller={playback} stamp={(f) => `$t$ = ${formatNumber((ROLL_TIMES[1] ?? 0) * sampleAt(f))}`} />
        </div>
      }
      playback={playback}
      readouts={[
        { label: 'status', value: status },
        { label: 'recovered prey term (true $-0.9xy$)', value: recovered ? term(recovered[0] ?? []) : '…' },
        { label: 'recovered predator term (true $0.8xy$)', value: recovered ? term(recovered[1] ?? []) : '…' },
        {
          label: 'training MSE (neural ODE / UDE)',
          value: models ? `${formatNumber(models.nodeLoss)} / ${formatNumber(models.udeLoss)}` : '…',
        },
      ]}
    >
      <div className="flex flex-col gap-4">
        <ResponsiveChart aspect={720 / 280} build={buildSeries} />
        <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
          <ResponsiveChart aspect={1.3} build={buildPhase} />
          <ResponsiveChart aspect={1.3} build={buildMissing} />
        </div>
      </div>
    </FigureFrame>
  )
}
