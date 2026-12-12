import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, Select, useJob, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import { CONFIGS, LABEL_COUNTS, REPEATS, summarise, TEST_POINTS } from './protocol-study'
import type { ProtocolStudyInput, protocolStudy } from './protocol-study.stage'

type Validation = 'large' | 'small'
const VALIDATIONS: { value: Validation; label: string }[] = [
  { value: 'large', label: 'large validation set (500 labelled points)' },
  { value: 'small', label: 'realistic validation set (as many points as labels)' },
]
type Run = ReturnType<typeof protocolStudy>

/** The last finished result, kept while a new one runs. */
function useLastResult<R>(result: R | undefined): R | undefined {
  const [held, setHeld] = useState<R | undefined>(result)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

/**
 * The gain of a semi-supervised method over its supervised baseline depends on how well the baseline was tuned and on
 * how large the validation set was: Laplacian regularised least squares against kernel ridge regression on two moons.
 */
export function EvaluationProtocol() {
  const t = useTokens()
  const { values, set } = useParams({ budget: 1, validation: 'large' as Validation, seed: 1 })
  const { budget, validation, seed } = values

  // The study (about a second) runs in the site's stage worker; the last one stays drawn, faded, while a new one runs.
  const stages = useMemo(
    () => [
      contentStage<undefined, Run>({
        name: 'running the study',
        module: 'evaluating-semi-supervised-learning/protocol-study',
        fn: 'protocolStudy',
        input: (): ProtocolStudyInput => ({ seed }),
      }),
    ],
    [seed],
  )
  const job = useJob<Run>({ stages, inputs: [seed] })
  const run = useLastResult(job.phase === 'done' ? job.result : undefined)
  const stale = run === undefined || run.seed !== seed
  const rows = useMemo(() => (run ? summarise(run.study, budget, validation) : []), [run, budget, validation])

  const m = rows.length > 0 ? LABEL_COUNTS : []
  const apparent = rows.map((r) => r.semiSupervised - r.baseline)
  const fair = rows.map((r) => r.semiSupervised - r.tunedBaseline)
  const last = LABEL_COUNTS.length - 1
  const opacity = stale ? 0.4 : 1
  const shown = (v: number | undefined) =>
    v === undefined ? (job.phase === 'error' ? 'failed' : 'running…') : formatNumber(v)

  const buildAccuracy = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'semi-supervised (tuned on all settings)',
              x: m,
              y: rows.map((r) => r.semiSupervised),
              colour: t.tab0,
              markers: true,
              opacity,
            },
            {
              name: `baseline (${budget} setting${budget > 1 ? 's' : ''} tried)`,
              x: m,
              y: rows.map((r) => r.baseline),
              colour: t.tab1,
              markers: true,
              opacity,
            },
            {
              name: 'baseline tuned on all settings',
              x: m,
              y: rows.map((r) => r.tunedBaseline),
              colour: t.tab1,
              dash: 'dashed',
              opacity,
            },
          ]),
        ],
        {
          figure: fig,
          title: 'test accuracy',
          x: { label: 'labels per class', scale: 'log', limits: [0.8, 20] },
          y: { label: 'test accuracy', limits: [0.6, 1] },
        },
      ),
    [m, rows, budget, opacity, t],
  )

  const buildGain = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'over this baseline', x: m, y: apparent, colour: t.tab2, markers: true, opacity },
            { name: 'over the tuned baseline', x: m, y: fair, colour: t.tab2, dash: 'dashed', opacity },
            { name: 'no gain', x: [0.8, 20], y: [0, 0], colour: t.muted, width: 1, opacity: 0.7 },
          ]),
        ],
        {
          figure: fig,
          title: 'gain of the semi-supervised method',
          x: { label: 'labels per class', scale: 'log', limits: [0.8, 20] },
          y: { label: 'gain in test accuracy', limits: [-0.1, 0.3] },
        },
      ),
    [m, apparent, fair, opacity, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A weak baseline inflates the gain"
      caption={`Laplacian regularised least squares (the semi-supervised method) and kernel ridge regression on the labelled points alone (its supervised baseline) on 100 points of two moons, with 1 to 16 labels per class, averaged over ${REPEATS} draws and scored on ${TEST_POINTS} test points. Both methods have the same ${CONFIGS.length} hyperparameter settings (kernel lengthscale and ridge weight). The semi-supervised method is always tuned over all of them; the baseline is tuned over a random subset of the chosen size, averaged over every such subset. Left: test accuracy. Right: the gain of the semi-supervised method over this baseline (solid) and over the baseline tuned on all ${CONFIGS.length} settings (dashed). With one setting tried, the gain looks positive at every label count; tuned equally, the baseline catches up at 8 to 16 labels per class, and with data seed 1 it is slightly ahead there. Picking hyperparameters on a validation set as small as the labelled set picks worse settings for the semi-supervised method, which has more to tune, and shrinks its gain at one label per class.`}
      controls={
        <>
          <NumberField
            label="settings tried for the baseline"
            value={budget}
            onChange={(v) => set({ budget: v })}
            min={1}
            max={CONFIGS.length}
            integer
            ladder={[1, 2, 3, CONFIGS.length]}
            slider={false}
          />
          <Select
            label="hyperparameters picked on"
            value={validation}
            options={VALIDATIONS}
            onChange={(v) => set({ validation: v })}
          />
          <NumberField
            label="data seed"
            value={seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={999}
            integer
            slider={false}
          />
        </>
      }
      readouts={[
        { label: 'gain at 1 label per class', value: shown(apparent[0]) },
        { label: 'gain at 1, baseline tuned', value: shown(fair[0]) },
        { label: `gain at ${LABEL_COUNTS[last]} labels per class`, value: shown(apparent[last]) },
        { label: `gain at ${LABEL_COUNTS[last]}, baseline tuned`, value: shown(fair[last]) },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={720 / 280} narrowAspect={360 / 280} build={buildAccuracy} />
        <ResponsiveChart className="min-w-0" aspect={720 / 280} narrowAspect={360 / 280} build={buildGain} />
      </div>
    </FigureFrame>
  )
}
