import { useCallback, useMemo, useState } from 'react'
import { cartesian, histogram, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useJob, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import type { CalibrationInput, CalibrationStudy } from '../_shared/calibration-run'

const EDGES = Array.from({ length: 21 }, (_, i) => 0.3 + (0.7 * i) / 20)

/** A network trained with and without label smoothing, and how well its confidences match its accuracy. */
export function SmoothingCalibration() {
  const t = useTokens()
  const { values, set } = useParams({ epsilon: 0.1, epochs: 400, learningRate: 0.01, nTrain: 90, seed: 1 })
  const input = useMemo((): CalibrationInput => ({ ...values }), [values])
  const stages = useMemo(
    () => [
      contentStage<undefined, CalibrationStudy>({
        name: 'training',
        module: 'training/_shared/calibration-run',
        fn: 'study',
        input: () => input,
      }),
    ],
    [input],
  )
  const job = useJob<CalibrationStudy>({ stages, inputs: [input] })
  const [last, setLast] = useState<CalibrationStudy | undefined>(undefined)
  const finished = job.phase === 'done' ? job.result : undefined
  if (finished !== undefined && finished !== last) setLast(finished)
  const run = finished ?? last
  const status =
    job.phase === 'running'
      ? `training… ${Math.round(100 * job.progress)}%`
      : job.phase === 'error'
        ? `training failed: ${String(job.error)}`
        : ''

  const buildReliability = useCallback(
    (fig: Figure) => {
      const series = run
        ? [
            { name: 'one-hot targets', x: run.plain.binConfidence, y: run.plain.binAccuracy, colour: t.tab0 },
            {
              name: `smoothed, $\\epsilon = ${formatNumber(values.epsilon)}$`,
              x: run.smoothed.binConfidence,
              y: run.smoothed.binAccuracy,
              colour: t.tab1,
            },
          ]
        : []
      return cartesian(
        [
          lines([{ name: 'perfect calibration', x: [0, 1], y: [0, 1], colour: t.muted, dash: 'dashed' }]),
          ...(series.length > 0 ? [lines(series), points(series)] : []),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: 'mean confidence in bin', limits: [0.3, 1] },
          y: { label: 'accuracy in bin', limits: [0.3, 1] },
        },
      )
    },
    [run, values.epsilon, t],
  )

  const buildHistogram = useCallback(
    (fig: Figure) =>
      cartesian(
        run
          ? [
              histogram(run.plain.confidences, { bins: EDGES, name: 'one-hot targets', colour: t.tab0, outline: true }),
              histogram(run.smoothed.confidences, { bins: EDGES, name: 'smoothed', colour: t.tab1, outline: true }),
            ]
          : [],
        {
          figure: fig,
          x: { label: 'top-label confidence', limits: [0.3, 1] },
          y: { label: 'test points' },
        },
      ),
    [run, t],
  )

  const show = (f: (r: CalibrationStudy) => number) => (run ? formatNumber(f(run)) : '…')

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Label smoothing and calibration"
      caption={`Three overlapping Gaussian classes, ${values.nTrain} training points and 3000 test points; a network with two hidden layers of 64 ReLU units trained by full-batch Adam, once on one-hot targets (blue) and once on targets smoothed by $\\epsilon$ (orange). Left: the reliability diagram of the top-label confidence in 10 bins: a calibrated network lies on the dashed diagonal, an overconfident one below it. Right: the confidences of the test points. The one-hot network puts almost every point above 0.95 while being right on about three in four; smoothing caps the confidence near $1 - \\epsilon + \\epsilon/K$ with $K = 3$ and moves the curve towards the diagonal.${status ? ` (${status})` : ''}`}
      controls={
        <>
          <NumberField
            label="smoothing $\epsilon$"
            value={values.epsilon}
            onChange={(v) => set({ epsilon: v })}
            min={0.01}
            max={0.5}
            step={0.01}
            ladder={[0.05, 0.1, 0.2, 0.3]}
          />
          <NumberField
            label="epochs"
            value={values.epochs}
            onChange={(v) => set({ epochs: v })}
            min={20}
            max={1000}
            integer
            ladder={[50, 100, 200, 400, 800]}
          />
          <NumberField
            label="learning rate"
            value={values.learningRate}
            onChange={(v) => set({ learningRate: v })}
            min={0.0005}
            max={0.1}
            log
            ladder={[0.001, 0.003, 0.01, 0.03]}
          />
          <NumberField
            label="training points"
            value={values.nTrain}
            onChange={(v) => set({ nTrain: v })}
            min={30}
            max={600}
            integer
            ladder={[30, 90, 300, 600]}
          />
          <NumberField label="seed" value={values.seed} onChange={(v) => set({ seed: v })} min={0} max={999} integer />
        </>
      }
      readouts={[
        {
          label: 'accuracy: one-hot / smoothed',
          value: `${show((r) => r.plain.accuracy)} / ${show((r) => r.smoothed.accuracy)}`,
        },
        {
          label: 'mean confidence: one-hot / smoothed',
          value: `${show((r) => r.plain.confidence)} / ${show((r) => r.smoothed.confidence)}`,
        },
        { label: 'ECE: one-hot / smoothed', value: `${show((r) => r.plain.ece)} / ${show((r) => r.smoothed.ece)}` },
        {
          label: 'test NLL: one-hot / smoothed',
          value: `${show((r) => r.plain.nll)} / ${show((r) => r.smoothed.nll)}`,
        },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" square build={buildReliability} />
        <ResponsiveChart className="min-w-0" square build={buildHistogram} />
      </div>
    </FigureFrame>
  )
}
