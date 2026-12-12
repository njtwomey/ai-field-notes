import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useJob, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import { useLastResult } from '../_shared/use-last-result'
import type { ComplementaryCurvesInput, complementaryCurves } from './complementary-training.stage'

type Curves = ReturnType<typeof complementaryCurves>

const HIDDEN = 32
/** The risk axis stops here; the unbiased run's estimate keeps falling far below it. */
const RISK_FLOOR = -3

/**
 * One ReLU network trained on ring data three ways: ordinary labels, the unbiased complementary-label risk, and the
 * gradient-ascent correction. Test accuracy and the unbiased risk estimate on the training set, step by step.
 */
export function ComplementaryTraining() {
  const t = useTokens()
  const { values, set } = useParams({ classes: 4, perClass: 150, spread: 1.2, steps: 200, rate: 0.01, seed: 1 })
  const { classes, perClass, spread, steps, rate, seed } = values
  const tag = `${classes}/${perClass}/${spread}/${steps}/${rate}/${seed}`
  const stages = useMemo(
    () => [
      contentStage<undefined, Curves>({
        name: 'training on ordinary and complementary labels',
        module: 'complementary-labels/complementary-training',
        fn: 'complementaryCurves',
        input: (): ComplementaryCurvesInput => ({ tag, classes, perClass, spread, hidden: HIDDEN, steps, rate, seed }),
      }),
    ],
    [tag, classes, perClass, spread, steps, rate, seed],
  )
  const job = useJob<Curves>({ stages, inputs: [tag] })
  const run = useLastResult(job.phase === 'done' ? job.result : undefined)
  const stale = run === undefined || run.tag !== tag
  const xs = useMemo(() => (run ? run.ordinary.risk.map((_, i) => i) : []), [run])
  const last = Math.max(1, xs.length - 1)
  const opacity = stale ? 0.4 : 1

  const buildAccuracy = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'ordinary labels',
              x: xs,
              y: run ? run.ordinary.testAccuracy : [],
              colour: t.muted,
              dash: 'dashed',
              opacity,
            },
            {
              name: 'complementary, unbiased risk',
              x: xs,
              y: run ? run.unbiased.testAccuracy : [],
              colour: t.tab0,
              opacity,
            },
            {
              name: 'complementary, gradient ascent',
              x: xs,
              y: run ? run.ascent.testAccuracy : [],
              colour: t.tab2,
              opacity,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'training step', limits: [0, last] },
          y: { label: 'test accuracy', limits: [0, 1] },
        },
      ),
    [run, xs, last, opacity, t],
  )

  const buildRisk = useCallback(
    (fig: Figure) => {
      const clamp = (ys: number[]) => ys.map((v) => Math.max(RISK_FLOOR, v))
      return cartesian(
        [
          lines([
            { name: 'zero', x: [0, last], y: [0, 0], colour: t.muted, dash: 'dotted', width: 1 },
            {
              name: 'ordinary labels',
              x: xs,
              y: run ? clamp(run.ordinary.risk) : [],
              colour: t.muted,
              dash: 'dashed',
              opacity,
            },
            {
              name: 'complementary, unbiased risk',
              x: xs,
              y: run ? clamp(run.unbiased.risk) : [],
              colour: t.tab0,
              opacity,
            },
            {
              name: 'complementary, gradient ascent',
              x: xs,
              y: run ? clamp(run.ascent.risk) : [],
              colour: t.tab2,
              opacity,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'training step', limits: [0, last] },
          y: { label: 'unbiased risk estimate R̂ (training)', limits: [RISK_FLOOR, 2] },
        },
      )
    },
    [run, xs, last, opacity, t],
  )

  const final = (ys: number[] | undefined) => (ys && ys.length > 0 ? formatNumber(ys[ys.length - 1]) : '…')

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Complementary labels: the unbiased risk runs away, gradient ascent holds it"
      caption={`K Gaussian clusters on a ring of radius 3, one class each, from the engine's clusterAssumption generator. Every training point gets one complementary label drawn uniformly from the K − 1 wrong classes. The same ReLU network (two hidden layers of ${HIDDEN} units) is trained by full-batch Adam from the same start three times: on the ordinary labels with cross-entropy (dashed), on the unbiased complementary-label risk with cross-entropy, and with the gradient-ascent correction, which ascends the negative per-class terms whenever one appears. Left: accuracy on 1000 fresh points. Right: the unbiased risk estimate R̂ on the training set for each network; values below ${RISK_FLOOR} are drawn at ${RISK_FLOOR}. With the defaults the unbiased run drives R̂ below −1000 within 150 steps and its accuracy falls from 0.92 to about 0.87, the corrected run keeps R̂ near zero and ends near 0.90, and ordinary labels hold 0.92.`}
      controls={
        <>
          <NumberField
            label="classes K"
            value={classes}
            onChange={(v) => set({ classes: v })}
            min={3}
            max={10}
            integer
            slider={false}
          />
          <NumberField
            label="points per class"
            value={perClass}
            onChange={(v) => set({ perClass: v })}
            min={20}
            max={400}
            integer
            ladder={[30, 150, 400]}
            slider={false}
          />
          <NumberField
            label="cluster spread"
            value={spread}
            onChange={(v) => set({ spread: v })}
            min={0.3}
            max={2}
            step={0.1}
            slider={false}
          />
          <NumberField
            label="training steps"
            value={steps}
            onChange={(v) => set({ steps: v })}
            min={10}
            max={400}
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
        {
          label: 'final accuracy, ordinary',
          value: job.phase === 'error' ? 'failed' : final(run?.ordinary.testAccuracy),
        },
        { label: 'final accuracy, unbiased', value: final(run?.unbiased.testAccuracy) },
        { label: 'final accuracy, gradient ascent', value: final(run?.ascent.testAccuracy) },
        { label: 'final R̂, unbiased run', value: final(run?.unbiased.risk) },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={720 / 280} narrowAspect={360 / 280} build={buildAccuracy} />
        <ResponsiveChart className="min-w-0" aspect={720 / 280} narrowAspect={360 / 280} build={buildRisk} />
      </div>
    </FigureFrame>
  )
}
