import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  ResponsiveChart,
  Toggle,
  useJob,
  useParams,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import {
  type CalibrationStudy,
  type CalibrationStudyInput,
  ESTIMATES,
  type Estimate,
  type Rebalancing,
} from '../_shared/prior-correction'
import { useLastResult } from '../_shared/use-last-result'

type Strategy = 'uniform' | 'quantile'

const REBALANCING: { value: Rebalancing; label: string }[] = [
  { value: 'weights', label: 'Logistic regression, balanced class weights' },
  { value: 'undersample', label: 'Logistic regression on a balanced undersample' },
  { value: 'forest', label: 'Balanced random forest (100 trees)' },
]
const STRATEGIES: { value: Strategy; label: string }[] = [
  { value: 'quantile', label: 'Equal mass' },
  { value: 'uniform', label: 'Equal width' },
]

/**
 * Reliability curves of a classifier trained on rebalanced data, on a test sample at the deployment prevalence: the
 * raw output, the analytic prior correction, and Platt scaling and isotonic regression fitted on a held-out sample.
 * The training, recalibration and scoring run in the stage worker on omai-engine calls.
 */
export function PriorCorrectionReliability() {
  const t = useTokens()
  const { values, set } = useParams({
    rebalancing: 'weights' as Rebalancing,
    ratio: 50,
    positives: 100,
    calibrationPositives: 50,
    bins: 10,
    strategy: 'quantile' as Strategy,
    zoom: false as boolean,
    seed: 0,
  })
  const { rebalancing, ratio, positives, calibrationPositives, bins, strategy, zoom, seed } = values

  const input: CalibrationStudyInput = useMemo(
    () => ({ rebalancing, ratio, positives, calibrationPositives, bins, strategy, seed }),
    [rebalancing, ratio, positives, calibrationPositives, bins, strategy, seed],
  )
  const stages = useMemo(
    () => [
      contentStage<undefined, CalibrationStudy>({
        name: 'training and recalibrating',
        module: 'imbalanced-classes/_shared/prior-correction',
        fn: 'calibrationRun',
        input: () => input,
      }),
    ],
    [input],
  )
  const job = useJob<CalibrationStudy>({ stages, inputs: [input] })
  const study = useLastResult(job.phase === 'done' ? job.result : undefined)

  const series = useMemo(
    (): Record<Estimate, { name: string; colour: string }> => ({
      raw: { name: 'raw output $q$', colour: t.tab0 },
      corrected: { name: 'prior-corrected', colour: t.tab1 },
      platt: { name: 'Platt scaling', colour: t.tab2 },
      isotonic: { name: 'isotonic regression', colour: t.tab3 },
    }),
    [t],
  )

  const top = zoom ? 0.3 : 1
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'perfect calibration', x: [0, 1], y: [0, 1], colour: t.muted, dash: 'dotted', width: 1 },
            ...(study
              ? [
                  {
                    name: 'distortion $q / (q + \\kappa(1 - q))$',
                    x: study.theory.q,
                    y: study.theory.p,
                    colour: t.muted,
                    dash: 'dashed' as const,
                    width: 1,
                  },
                  ...ESTIMATES.map((e) => ({
                    name: series[e].name,
                    x: study.estimates[e].predicted,
                    y: study.estimates[e].observed,
                    colour: series[e].colour,
                  })),
                ]
              : []),
          ]),
          ...(study
            ? ESTIMATES.filter((e) => study.estimates[e].predicted.length > 0).map((e) =>
                points([
                  {
                    name: `${series[e].name}, bins`,
                    x: study.estimates[e].predicted,
                    y: study.estimates[e].observed,
                    colour: series[e].colour,
                    size: 6,
                  },
                ]),
              )
            : []),
        ],
        {
          figure: fig,
          title: 'Reliability on the test sample',
          aspect: 'equal',
          x: { label: 'mean predicted probability in bin', limits: [0, top] },
          y: { label: 'observed frequency of positives', limits: [0, top] },
        },
      ),
    [study, series, top, t],
  )

  const row = (key: 'ece' | 'brier' | 'auroc') =>
    study ? ESTIMATES.map((e) => formatNumber(study.estimates[e][key])).join(' · ') : '…'
  const status =
    job.phase === 'running'
      ? ` (Training: ${Math.round(100 * job.progress)}%.)`
      : job.phase === 'error'
        ? ` (Training failed: ${String(job.error)}.)`
        : ''

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Prior correction and recalibration after rebalancing"
      purpose="Show that a model trained on rebalanced data overstates the rare class by the odds factor $\kappa$, that subtracting $\log\kappa$ from its logit removes the distortion, and what Platt scaling and isotonic regression on held-out data add."
      caption={`Two Gaussian classes with identity covariance and means 2 apart, one positive per ${ratio} negatives in the training, calibration and test samples. The model is trained on rebalanced data, so its odds are multiplied by $\\kappa$ = ${ratio}. Each curve bins the test predictions (${bins} bins, ${strategy === 'quantile' ? 'equal mass' : 'equal width'}) and plots the share of positives in a bin against the mean prediction there. The raw output follows the dashed distortion curve, far below the diagonal. The prior correction $q / (q + \\kappa(1 - q))$ of the raw output $q$ needs no held-out data; Platt scaling and isotonic regression are fitted on a held-out sample with ${calibrationPositives} positives at the deployment prevalence. Readouts list raw · corrected · Platt · isotonic. Zoom in to see the low probabilities, where most cases lie.${status}`}
      controls={
        <>
          <Select
            label="Rebalanced model"
            value={rebalancing}
            options={REBALANCING}
            onChange={(v) => set({ rebalancing: v })}
          />
          <NumberField
            label="Negatives per positive"
            value={ratio}
            onChange={(v) => set({ ratio: v })}
            min={5}
            max={100}
            step={5}
            integer
          />
          <NumberField
            label="Training positives"
            value={positives}
            onChange={(v) => set({ positives: v })}
            min={10}
            max={300}
            step={10}
            integer
            ladder={[20, 100, 300]}
          />
          <NumberField
            label="Calibration-set positives"
            value={calibrationPositives}
            onChange={(v) => set({ calibrationPositives: v })}
            min={5}
            max={300}
            step={5}
            integer
            ladder={[10, 50, 200]}
          />
          <NumberField
            label="Reliability bins"
            value={bins}
            onChange={(v) => set({ bins: v })}
            min={3}
            max={20}
            step={1}
            integer
          />
          <Select label="Bins" value={strategy} options={STRATEGIES} onChange={(v) => set({ strategy: v })} />
          <Toggle label="Zoom to [0, 0.3]" value={zoom} onChange={(v) => set({ zoom: v })} />
          <NumberField label="Seed" value={seed} onChange={(v) => set({ seed: v })} min={0} max={99} step={1} integer />
        </>
      }
      readouts={[
        { label: '$\\kappa$, $-\\log\\kappa$', value: `${ratio}, ${formatNumber(-Math.log(ratio))}` },
        {
          label: 'Platt a, b',
          value: study ? `${formatNumber(study.platt.a)}, ${formatNumber(study.platt.b)}` : '…',
        },
        { label: 'Calibration error', value: row('ece') },
        { label: 'Brier score', value: row('brier') },
        { label: 'AUROC', value: row('auroc') },
      ]}
    >
      <ResponsiveChart square build={build} />
    </FigureFrame>
  )
}
