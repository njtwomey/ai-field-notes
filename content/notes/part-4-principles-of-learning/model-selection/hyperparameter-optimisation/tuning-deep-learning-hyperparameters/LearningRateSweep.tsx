import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines, points, referenceLines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useJob, useParams, useTokens, Select } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import type { SweepInput } from './learning-rate-sweep.stage'

/** Learning rates on a half-decade grid, as log10 values. */
const LOG_RATES = [-3.5, -3, -2.5, -2, -1.5, -1, -0.5, 0, 0.5]
const RATES = LOG_RATES.map((e) => 10 ** e)
/** Losses above this are off the chart (chance level is ln 2 = 0.69). */
const CEILING = 1
type Optimiser = 'Adam' | 'SGD with momentum'
const OPTIMISERS: { value: Optimiser; label: string }[] = [
  { value: 'Adam', label: 'Adam' },
  { value: 'SGD with momentum', label: 'SGD with momentum' },
]
const NONE: number[][] = []

/** The last finished result, kept while a new one runs (faded), and `initial` before the first. */
function useLastResult<R>(result: R | undefined, initial: R): R {
  const [held, setHeld] = useState(initial)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

/** A learning-rate sweep of a small network: validation loss against learning rate, one point per seed. */
export function LearningRateSweep() {
  const t = useTokens()
  const { values, set } = useParams({ optimiser: 'Adam' as Optimiser, batch: 32, steps: 200, seeds: 3 })
  const { optimiser, batch, steps, seeds } = values
  // Two-moons data, a 2-16-16-1 ReLU network and a constant learning rate, trained in the stage worker.
  const stages = useMemo(
    () => [
      contentStage<undefined, number[][]>({
        name: 'training',
        module: 'tuning-deep-learning-hyperparameters/learning-rate-sweep',
        fn: 'learningRateSweep',
        input: (): SweepInput => ({
          optimiser: optimiser === 'Adam' ? 'adam' : 'sgd',
          rates: RATES,
          batch,
          steps,
          seeds,
        }),
      }),
    ],
    [optimiser, batch, steps, seeds],
  )
  const job = useJob<number[][]>({ stages, inputs: [optimiser, batch, steps, seeds] })
  const result = useLastResult(job.phase === 'done' ? job.result : undefined, NONE)
  const ready = result.length === RATES.length
  const stale = job.phase === 'running'
  const losses = useMemo(() => (ready ? result : RATES.map(() => [NaN])), [ready, result])

  const summary = useMemo(() => {
    const means = losses.map((row) => row.reduce((a, b) => a + b, 0) / row.length)
    const finite = means.map((m, i) => (Number.isFinite(m) ? i : -1)).filter((i) => i >= 0)
    const best = finite.length ? finite.reduce((a, i) => (means[i] < means[a] ? i : a), finite[0]) : 0
    const row = losses[best]
    const sd = row.length > 1 ? Math.sqrt(row.reduce((a, v) => a + (v - means[best]) ** 2, 0) / (row.length - 1)) : NaN
    const all = losses.flatMap((r, i) => r.map((v) => [RATES[i], v] as const))
    const shown = all.filter(([, v]) => Number.isFinite(v) && v <= CEILING)
    return { means, best, sd, shown, off: all.length - shown.length }
  }, [losses])

  const curve = useMemo(() => {
    const keep = summary.means.map((m, i) => (Number.isFinite(m) && m <= CEILING ? i : -1)).filter((i) => i >= 0)
    return { x: keep.map((i) => RATES[i]), y: keep.map((i) => summary.means[i]) }
  }, [summary])

  const bestRate = ready ? RATES[summary.best] : NaN
  const show = (v: number) => (Number.isFinite(v) ? formatNumber(v) : '—')
  const build = useCallback(
    (fig: Figure) => {
      const opacity = stale ? 0.4 : 1
      return cartesian(
        [
          ...(summary.shown.length > 0
            ? [
                points([
                  {
                    name: 'one run',
                    x: summary.shown.map((p) => p[0]),
                    y: summary.shown.map((p) => p[1]),
                    colour: t.tab0,
                    size: 5,
                    opacity,
                  },
                ]),
              ]
            : []),
          ...(curve.x.length > 0
            ? [
                lines([
                  { name: 'mean over seeds', x: curve.x, y: curve.y, colour: t.tab0, width: 2, markers: true, opacity },
                ]),
              ]
            : []),
          referenceLines(
            { x: ready ? [{ value: bestRate, label: 'best mean' }] : [] },
            { colour: t.fg, dash: 'dashed' },
          ),
          referenceLines(
            { y: [{ value: Math.log(2), label: 'constant prediction' }] },
            { colour: t.muted, dash: 'dashed' },
          ),
        ],
        {
          figure: fig,
          x: { label: 'learning rate', scale: 'log', limits: [1e-4, 10], format: 'power' },
          y: { label: 'validation cross-entropy', limits: [0, CEILING] },
        },
      )
    },
    [summary, curve, ready, bestRate, stale, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A learning-rate sweep"
      caption={`A network with two hidden layers of 16 ReLU units, trained on 200 points of the two-moons data and scored by its cross-entropy on 1000 fresh points from the same distribution. Each learning rate on a half-decade grid is trained once per seed (the seed sets the initial weights and the order of the minibatches); the points are single runs and the curve their mean. The learning rate is constant, the number of training steps is fixed, and nothing else is tuned. Runs whose loss is above ${CEILING}, or that diverge, are left off the chart and counted in the readouts; a constant prediction of one half scores $\\ln 2 = 0.69$ (grey, dashed). The ink dashed line marks the learning rate with the lowest mean. Change the batch size or the optimiser and watch the best learning rate move.`}
      controls={
        <>
          <Select label="optimiser" value={optimiser} options={OPTIMISERS} onChange={(v) => set({ optimiser: v })} />
          <NumberField
            label="batch size"
            value={batch}
            onChange={(v) => set({ batch: v })}
            min={4}
            max={128}
            integer
            ladder={[8, 32, 128]}
          />
          <NumberField
            label="training steps"
            value={steps}
            onChange={(v) => set({ steps: v })}
            min={50}
            max={400}
            integer
            ladder={[100, 200, 400]}
          />
          <NumberField
            label="seeds per learning rate"
            value={seeds}
            onChange={(v) => set({ seeds: v })}
            min={1}
            max={5}
            integer
            ladder={[1, 3, 5]}
          />
        </>
      }
      readouts={[
        { label: 'best learning rate', value: show(bestRate) },
        { label: 'mean loss there', value: ready ? show(summary.means[summary.best]) : '—' },
        { label: 'spread over seeds (sd)', value: ready ? show(summary.sd) : '—' },
        { label: 'runs off the chart', value: ready ? String(summary.off) : '—' },
        ...(job.phase === 'running'
          ? [{ label: job.stageName ?? 'training', value: `${Math.round(100 * job.progress)}%` }]
          : []),
      ]}
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
