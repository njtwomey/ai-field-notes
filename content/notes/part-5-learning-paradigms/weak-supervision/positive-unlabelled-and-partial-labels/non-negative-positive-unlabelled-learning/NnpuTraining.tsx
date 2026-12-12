import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useJob, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import { useLastResult } from '../_shared/use-last-result'
import type { PuCurvesInput, puTrainingCurves } from './pu-training.stage'

type Curves = ReturnType<typeof puTrainingCurves>

const HIDDEN = 32
const SEPARATION = 2.5

/**
 * uPU against nnPU with a two-layer ReLU network on positive-unlabelled data from the engine's generator: the
 * empirical negative-class risk on the training data, and the test error, step by step.
 */
export function NnpuTraining() {
  const t = useTokens()
  const { values, set } = useParams({
    prior: 0.4,
    positives: 50,
    unlabelled: 300,
    features: 20,
    steps: 200,
    rate: 0.01,
    seed: 1,
  })
  const { prior, positives, unlabelled, features, steps, rate, seed } = values
  const tag = `${prior}/${positives}/${unlabelled}/${features}/${steps}/${rate}/${seed}`
  const stages = useMemo(
    () => [
      contentStage<undefined, Curves>({
        name: 'training uPU, nnPU and the naive fit',
        module: 'non-negative-positive-unlabelled-learning/pu-training',
        fn: 'puTrainingCurves',
        input: (): PuCurvesInput => ({
          tag,
          prior,
          positives,
          unlabelled,
          features,
          separation: SEPARATION,
          hidden: HIDDEN,
          steps,
          rate,
          seed,
        }),
      }),
    ],
    [tag, prior, positives, unlabelled, features, steps, rate, seed],
  )
  const job = useJob<Curves>({ stages, inputs: [tag] })
  const run = useLastResult(job.phase === 'done' ? job.result : undefined)
  const stale = run === undefined || run.tag !== tag
  const xs = useMemo(() => (run ? run.upu.negativeRisk.map((_, i) => i) : []), [run])
  const last = xs.length - 1

  const buildRisk = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'zero',
              x: [0, Math.max(1, last)],
              y: [0, 0],
              colour: t.muted,
              dash: 'dashed',
              width: 1,
            },
            {
              name: 'uPU',
              x: xs,
              y: run ? run.upu.negativeRisk : [],
              colour: t.tab0,
              opacity: stale ? 0.4 : 1,
            },
            {
              name: 'nnPU',
              x: xs,
              y: run ? run.nnpu.negativeRisk : [],
              colour: t.tab1,
              opacity: stale ? 0.4 : 1,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'training step', limits: [0, Math.max(1, last)] },
          y: { label: 'R̂u⁻ − π R̂p⁻ (training)', limits: [-0.6, 0.6] },
        },
      ),
    [run, xs, last, stale, t],
  )

  const buildError = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'unlabelled as negative',
              x: xs,
              y: run ? run.naive : [],
              colour: t.muted,
              dash: 'dashed',
              opacity: stale ? 0.4 : 1,
            },
            {
              name: 'uPU',
              x: xs,
              y: run ? run.upu.testError : [],
              colour: t.tab0,
              opacity: stale ? 0.4 : 1,
            },
            {
              name: 'nnPU',
              x: xs,
              y: run ? run.nnpu.testError : [],
              colour: t.tab1,
              opacity: stale ? 0.4 : 1,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'training step', limits: [0, Math.max(1, last)] },
          y: { label: 'test error', limits: [0, 0.6] },
        },
      ),
    [run, xs, last, stale, t],
  )

  const at = (series: number[] | undefined) =>
    series && series.length > 0 ? formatNumber(series[series.length - 1]) : '…'
  const lowest = (series: number[] | undefined) =>
    series && series.length > 0 ? formatNumber(Math.min(...series)) : '…'

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The unbiased PU risk goes negative; the non-negative one does not"
      caption={`Positive-unlabelled data from the engine's generator: two Gaussian classes in d dimensions whose means are ${SEPARATION} apart, class prior π, n_p labelled positives and an independent unlabelled sample of n_u points. The same ReLU network (two hidden layers of ${HIDDEN} units) is trained by full-batch Adam three times from the same start: on the unbiased PU risk (uPU), on the non-negative risk (nnPU: when the negative-class estimate is below zero the step ascends it instead), both with the sigmoid loss, and on the logistic loss with unlabelled points taken as negatives. Left: the empirical negative-class risk R̂u⁻ − π R̂p⁻ on the training data. Its population value is (1 − π) times the risk on the negatives and cannot be negative; with the sigmoid loss its empirical value cannot fall below −π. Right: the error on 1000 fresh labelled points. With the defaults uPU's estimate falls to about −0.35 within 200 steps and its test error rises from about 0.14 to 0.27, while nnPU holds its estimate at zero and its error near 0.15. The naive fit predicts too few positives and ends near 0.31. With 200 labelled positives the uPU estimate stops near −0.13 and the two errors differ by about 0.01.`}
      controls={
        <>
          <NumberField
            label="class prior π"
            value={prior}
            onChange={(v) => set({ prior: v })}
            min={0.1}
            max={0.8}
            step={0.05}
            slider={false}
          />
          <NumberField
            label="labelled positives n_p"
            value={positives}
            onChange={(v) => set({ positives: v })}
            min={10}
            max={400}
            integer
            ladder={[20, 50, 100, 300]}
            slider={false}
          />
          <NumberField
            label="unlabelled points n_u"
            value={unlabelled}
            onChange={(v) => set({ unlabelled: v })}
            min={50}
            max={1000}
            integer
            ladder={[100, 300, 1000]}
            slider={false}
          />
          <NumberField
            label="features d"
            value={features}
            onChange={(v) => set({ features: v })}
            min={2}
            max={50}
            integer
            ladder={[2, 5, 20, 50]}
            slider={false}
          />
          <NumberField
            label="training steps"
            value={steps}
            onChange={(v) => set({ steps: v })}
            min={10}
            max={500}
            integer
            ladder={[50, 200, 400]}
            slider={false}
          />
          <NumberField
            label="Adam step size"
            value={rate}
            onChange={(v) => set({ rate: v })}
            min={0.0005}
            max={0.1}
            step={0.0005}
            ladder={[0.003, 0.01, 0.03]}
            slider={false}
          />
          <NumberField
            label="seed"
            value={seed}
            onChange={(v) => set({ seed: v })}
            min={0}
            max={999}
            integer
            slider={false}
          />
        </>
      }
      readouts={[
        { label: 'lowest uPU estimate', value: lowest(run?.upu.negativeRisk) },
        { label: 'final test error, uPU', value: at(run?.upu.testError) },
        { label: 'final test error, nnPU', value: at(run?.nnpu.testError) },
        { label: 'final test error, naive', value: job.phase === 'error' ? 'failed' : at(run?.naive) },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={720 / 280} narrowAspect={360 / 280} build={buildRisk} />
        <ResponsiveChart className="min-w-0" aspect={720 / 280} narrowAspect={360 / 280} build={buildError} />
      </div>
    </FigureFrame>
  )
}
