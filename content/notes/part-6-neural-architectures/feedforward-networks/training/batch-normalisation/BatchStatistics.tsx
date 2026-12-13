import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useJob, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import { EVAL_SIZES, N_TEST, N_TRAIN, WIDTH, type BatchNormInput, type BatchNormStudy } from '../_shared/batchnorm-run'

const SIZE_RANGE: [number, number] = [0.7, 360]

/** Batch statistics against running statistics, and how both depend on the batch size. */
export function BatchStatistics() {
  const t = useTokens()
  const { values, set } = useParams({ batchSize: 16, steps: 1000, learningRate: 0.01, momentum: 0.1, seed: 1 })
  const input = useMemo((): BatchNormInput => ({ ...values }), [values])
  const stages = useMemo(
    () => [
      contentStage<undefined, BatchNormStudy>({
        name: 'training',
        module: 'training/_shared/batchnorm-run',
        fn: 'study',
        input: () => input,
      }),
    ],
    [input],
  )
  const job = useJob<BatchNormStudy>({ stages, inputs: [input] })
  const [last, setLast] = useState<BatchNormStudy | undefined>(undefined)
  const finished = job.phase === 'done' ? job.result : undefined
  if (finished !== undefined && finished !== last) setLast(finished)
  const result = finished ?? last
  const status =
    job.phase === 'running'
      ? `training… ${Math.round(100 * job.progress)}%`
      : job.phase === 'error'
        ? `training failed: ${String(job.error)}`
        : 'done'

  const buildMeans = useCallback(
    (fig: Figure) => {
      if (!result) return cartesian([], { figure: fig, x: { scale: 'log', limits: SIZE_RANGE } })
      const xs = result.sizes.flatMap((m, k) => (result.batchMeans[k] ?? []).map(() => m))
      const ys = result.batchMeans.flat()
      const grid = Array.from({ length: 60 }, (_, i) => 2 ** ((8.2 * i) / 59))
      const spread = (sign: number) => grid.map((m) => result.testMean + (sign * result.testStd) / Math.sqrt(m))
      return cartesian(
        [
          lines([
            { name: 'mean $\\pm$ sd$/\\sqrt{m}$', x: grid, y: spread(1), colour: t.muted, dash: 'dashed' },
            { x: grid, y: spread(-1), colour: t.muted, dash: 'dashed' },
            {
              name: 'running mean',
              x: SIZE_RANGE,
              y: [result.runningMean, result.runningMean],
              colour: t.fg,
              width: 2,
            },
          ]),
          ...(xs.length > 0 ? [points([{ name: 'batch mean $\\mu_B$', x: xs, y: ys, colour: t.tab0, size: 4 }])] : []),
        ],
        {
          figure: fig,
          x: { label: 'batch size $m$', scale: 'log', limits: SIZE_RANGE },
          y: { label: 'feature mean' },
        },
      )
    },
    [result, t],
  )

  const buildAccuracy = useCallback(
    (fig: Figure) => {
      if (!result) return cartesian([], { figure: fig, x: { scale: 'log', limits: SIZE_RANGE } })
      return cartesian(
        [
          lines([
            {
              name: 'training mode (batch statistics)',
              x: result.sizes,
              y: result.trainModeAccuracy,
              colour: t.tab0,
              markers: true,
            },
            {
              name: 'evaluation mode (running statistics)',
              x: SIZE_RANGE,
              y: [result.evalAccuracy, result.evalAccuracy],
              colour: t.tab1,
            },
            {
              name: 'training batch size',
              x: [values.batchSize, values.batchSize],
              y: [0, 1],
              colour: t.muted,
              dash: 'dashed',
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'evaluation batch size', scale: 'log', limits: SIZE_RANGE },
          y: { label: 'test accuracy', limits: [0, 1] },
        },
      )
    },
    [result, values.batchSize, t],
  )

  const atTraining = result ? result.trainModeAccuracy[EVAL_SIZES.indexOf(values.batchSize)] : undefined

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Batch statistics and running statistics"
      caption={`A network with two hidden layers of ${WIDTH} units, each followed by batch normalisation and ReLU, trained by Adam on ${N_TRAIN} points of two spirals in minibatches of size $m$. Left: after training, the ${N_TEST} test points are split into random batches of each size; each dot is one batch's mean $\\mu_B$ of the first unit before its normalisation. The dashed curves are the test-set mean $\\pm$ its standard deviation over $\\sqrt{m}$, and the ink line is the running mean the layer kept during training. Right: test accuracy when the network normalises each test batch by its own statistics (training mode), and when it uses the running statistics (evaluation mode). A batch of one has zero variance, so every input is normalised to the same value and the prediction is a constant. Small training batches make the statistics noisy during training too; with $m = 2$ the network barely learns.`}
      controls={
        <>
          <NumberField
            label="training batch size $m$"
            value={values.batchSize}
            onChange={(v) => set({ batchSize: v })}
            min={2}
            max={256}
            integer
            ladder={[2, 4, 8, 16, 32, 64, 128]}
          />
          <NumberField
            label="steps"
            value={values.steps}
            onChange={(v) => set({ steps: v })}
            min={50}
            max={5000}
            integer
            ladder={[250, 1000, 3000]}
          />
          <NumberField
            label="learning rate"
            value={values.learningRate}
            onChange={(v) => set({ learningRate: v })}
            min={1e-4}
            max={0.1}
            log
            ladder={[0.001, 0.003, 0.01, 0.03]}
          />
          <NumberField
            label="running-average weight $\rho$"
            value={values.momentum}
            onChange={(v) => set({ momentum: v })}
            min={0.001}
            max={1}
            log
            ladder={[0.01, 0.1, 0.5, 1]}
          />
          <NumberField label="seed" value={values.seed} onChange={(v) => set({ seed: v })} min={0} max={999} integer />
        </>
      }
      readouts={[
        { label: 'test accuracy, evaluation mode', value: result ? formatNumber(result.evalAccuracy) : '…' },
        {
          label: 'test accuracy, training mode at batch size $m$',
          value: atTraining === undefined ? 'm not in 1, 2, 4, …, 256' : formatNumber(atTraining),
        },
        {
          label: 'running mean / test-set mean of the unit',
          value: result ? `${formatNumber(result.runningMean)} / ${formatNumber(result.testMean)}` : '…',
        },
        {
          label: 'last minibatch loss',
          value: result ? formatNumber(result.losses[result.losses.length - 1] ?? NaN) : '…',
        },
        { label: 'status', value: status },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={720 / 340} narrowAspect={350 / 300} build={buildMeans} />
        <ResponsiveChart className="min-w-0" aspect={720 / 340} narrowAspect={350 / 300} build={buildAccuracy} />
      </div>
    </FigureFrame>
  )
}
