import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useJob, useParams, useTokens, Select } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { cohenKappaScore } from 'omai-engine/metrics'
import { contentStage } from '@/workers/stage'
import type { EvaluationInput, EvaluationResult } from '../_shared/stream-evaluation'
import { fadingAverage, kappaTemporal, windowAverage } from '../_shared/stream-learners'

const LENGTH = 3000
const EVERY = 10
type Drift = 'abrupt' | 'gradual'
const DRIFTS = [
  { value: 'abrupt', label: 'abrupt' },
  { value: 'gradual', label: 'gradual' },
] as const

/**
 * Error estimates for one Hoeffding tree on a drifting stream: the cumulative prequential error, the prequential error
 * with a fading factor and over a sliding window, and the error on a holdout set fixed at the start, against the true
 * error under the concept in force.
 */
export function PrequentialEstimates() {
  const { values: fig, set } = useParams({ drift: 'abrupt' as Drift, noise: 0.1, alpha: 0.99, window: 200, seed: 1 })
  const { drift, noise, alpha, window: width, seed } = fig
  const t = useTokens()

  const input: EvaluationInput = useMemo(
    () => ({ drift, noise, seed, length: LENGTH, dim: 2, every: EVERY, test: 1000 }),
    [drift, noise, seed],
  )
  const stages = useMemo(
    () => [
      contentStage<undefined, EvaluationResult>({
        name: 'learning the stream',
        module: 'streaming-and-incremental-learning/_shared/stream-evaluation',
        fn: 'streamEvaluation',
        input: () => input,
      }),
    ],
    [input],
  )
  const job = useJob<EvaluationResult>({ stages, inputs: [input] })
  const result = job.result

  const estimates = useMemo(() => {
    if (!result) return null
    return {
      cumulative: fadingAverage(result.errors, 1),
      fading: fadingAverage(result.errors, alpha),
      windowed: windowAverage(result.errors, width),
    }
  }, [result, alpha, width])
  const steps = useMemo(() => (result ? result.errors.map((_, i) => i + 1) : []), [result])

  const series = useMemo(
    () => [
      { key: 'cumulative' as const, name: 'prequential, all examples', colour: t.tab0 },
      { key: 'fading' as const, name: `prequential, fading factor $\\alpha$ = ${alpha}`, colour: t.tab1 },
      { key: 'windowed' as const, name: `prequential, last ${width} examples`, colour: t.tab2 },
    ],
    [alpha, width, t],
  )

  const build = useCallback(
    (f: Figure) => {
      const drifts = result?.changepoints ?? []
      return cartesian(
        [
          lines([
            ...series.map((s) => ({ name: s.name, x: steps, y: estimates ? estimates[s.key] : [], colour: s.colour })),
            {
              name: 'holdout set from the first concept',
              x: result?.checkpoints ?? [],
              y: result?.holdoutError ?? [],
              colour: t.fg,
              dash: 'dashed' as const,
              width: 1.5,
            },
            {
              name: 'true error now',
              x: result?.checkpoints ?? [],
              y: result?.trueError ?? [],
              colour: t.fg,
              width: 2,
            },
            {
              name: 'drift point',
              x: drifts.flatMap((p) => [p, p, Number.NaN]),
              y: drifts.flatMap(() => [0, 1, Number.NaN]),
              colour: t.muted,
              dash: 'dotted' as const,
              width: 1,
            },
          ]),
        ],
        {
          figure: f,
          x: { label: 'examples $t$', limits: [0, LENGTH] },
          y: { label: 'error rate', limits: [0, 1] },
        },
      )
    },
    [result, estimates, series, steps, t],
  )

  const summary = useMemo(() => {
    if (!result || !estimates) return null
    const gap = (v: readonly number[]) =>
      result.checkpoints.reduce((s, c, i) => s + Math.abs((v[c - 1] ?? 0) - (result.trueError[i] ?? 0)), 0) /
      Math.max(1, result.checkpoints.length)
    const holdoutGap =
      result.trueError.reduce((s, e, i) => s + Math.abs((result.holdoutError[i] ?? 0) - e), 0) /
      Math.max(1, result.trueError.length)
    return {
      kappa: cohenKappaScore(result.labels, result.predictions).estimate.value,
      temporal: kappaTemporal(result.labels, result.predictions),
      gaps: series.map((s) => gap(estimates[s.key])),
      holdoutGap,
    }
  }, [result, estimates, series])

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Estimating the error of a stream learner"
      caption={`A Hoeffding tree learns a stream of ${LENGTH} examples with two standard normal features and two classes, predicting each example before it learns from it; the concept (a linear boundary) changes at the dotted lines, and a share of the labels (the noise) is replaced by a random class. The ink line is the true error: the chance the current tree misclassifies a fresh example from the concept in force, computed from the generator's known rule every ${EVERY} examples. The cumulative prequential error averages the whole history, so it starts high and later lags; the fading factor and the sliding window forget, and follow the true error after a drift. The dashed line scores the tree on a holdout set drawn from the first concept: it is right before the first drift and wrong after it. The readouts give each estimate's mean absolute distance from the true error. Computed in your browser's worker${job.phase === 'done' ? '' : ' (running…)'}.`}
      controls={
        <>
          <Select label="drift" value={drift} options={DRIFTS} onChange={(v) => set({ drift: v as Drift })} />
          <NumberField
            label="fading factor $\alpha$"
            value={alpha}
            onChange={(v) => set({ alpha: v })}
            min={0.5}
            max={1}
            step={0.001}
            ladder={[0.95, 0.99, 0.999]}
          />
          <NumberField
            label="window $W$ (examples)"
            value={width}
            onChange={(v) => set({ window: v })}
            min={10}
            max={2000}
            step={10}
            integer
            ladder={[50, 200, 1000]}
          />
          <NumberField
            label="label noise"
            value={noise}
            onChange={(v) => set({ noise: v })}
            min={0}
            max={0.5}
            step={0.05}
          />
          <NumberField
            label="seed"
            value={seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={999}
            step={1}
            integer
          />
        </>
      }
      readouts={
        summary
          ? [
              ...series.map((s, i) => ({ label: `mean gap: ${s.name}`, value: formatNumber(summary.gaps[i] ?? 0) })),
              { label: 'mean gap: holdout set', value: formatNumber(summary.holdoutGap) },
              { label: 'prequential accuracy $p$', value: formatNumber(summary.temporal.accuracy) },
              { label: 'Cohen $\\kappa$', value: formatNumber(summary.kappa) },
              { label: 'persistent classifier $p_{\\mathrm{per}}$', value: formatNumber(summary.temporal.persistent) },
              { label: '$\\kappa_{\\mathrm{per}}$', value: formatNumber(summary.temporal.kappaTemporal) },
            ]
          : [{ label: 'status', value: 'running…' }]
      }
    >
      <ResponsiveChart aspect={720 / 280} build={build} />
    </FigureFrame>
  )
}
