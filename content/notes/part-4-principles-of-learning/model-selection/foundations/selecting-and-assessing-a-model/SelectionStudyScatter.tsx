import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useJob, useParams, useTokens, Select } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import type { SelectionInput, SelectionStudy } from './selection-study.stage'

/** Points measuring each data set's true error: one fresh sample shared by every data set. */
const FRESH = 20000
const RANGE: [number, number] = [0.03, 0.22]
type Estimate = 'trainingError' | 'bestScore' | 'nestedScore' | 'testScore'
type Learner = SelectionInput['learner']
/** The four estimates, in the order of the steps, with the colour slot each has in the per-data-set figure. */
const ESTIMATES: { key: Estimate; label: string; short: string; slot: number }[] = [
  { key: 'trainingError', label: 'training error', short: 'training', slot: 1 },
  { key: 'bestScore', label: 'best 10-fold CV score', short: 'best CV', slot: 0 },
  { key: 'nestedScore', label: 'nested 10 × 10-fold CV', short: 'nested CV', slot: 2 },
  { key: 'testScore', label: 'test error on 25 rows', short: 'test set', slot: 2 },
]
const SHOWN_OPTIONS = ESTIMATES.map((e) => ({ value: e.key, label: e.label }))
const LEARNERS: { value: Learner; label: string }[] = [
  { value: 'pspline', label: 'P-spline (15 intervals)' },
  { value: 'ridge-polynomial', label: 'ridge on a degree-10 polynomial' },
]

const fmt = (v: number | undefined) =>
  v !== undefined && Number.isFinite(v) ? formatNumber(Number(v.toPrecision(3))) : '—'

/** The latest finished result, held while a new one computes. */
function useLastResult<R>(result: R | undefined): R | undefined {
  const [held, setHeld] = useState<R | undefined>(result)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

/**
 * The selection-and-assessment procedure of the note repeated over many data sets, one point per data set: each
 * estimate of the final model's error against its true error. Points on the diagonal are exact; the bias is the mean
 * offset below or above it, and the spread about the diagonal is each estimate's error on one data set. The study runs
 * in the stage worker.
 */
export function SelectionStudyScatter() {
  const t = useTokens()
  const { values, set } = useParams({ shown: 'bestScore' as Estimate, repeats: 200, learner: 'pspline' as Learner })
  const { shown, repeats, learner } = values
  const pick = ESTIMATES.find((e) => e.key === shown) ?? ESTIMATES[1]
  const stages = useMemo(
    () => [
      contentStage<undefined, SelectionStudy>({
        name: 'selecting and assessing',
        module: 'selecting-and-assessing-a-model/selection-study',
        fn: 'study',
        input: (): SelectionInput => ({ learner, repeats, fresh: FRESH }),
      }),
    ],
    [learner, repeats],
  )
  const job = useJob<SelectionStudy>({ stages, inputs: [stages] })
  const r = useLastResult(job.phase === 'done' ? job.result : undefined) ?? null
  const stale = job.phase === 'running'
  const truth = r?.summary.trueError.mean ?? NaN
  const opacity = stale ? 0.4 : 1
  const slot = useCallback((k: number) => [t.tab0, t.tab1, t.tab2][k] ?? t.fg, [t])
  const buildScatter = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'estimate = truth', x: RANGE, y: RANGE, colour: t.muted, dash: 'dashed', width: 1 }]),
          ...(r !== null && r.perRepeat.trueError.length > 0
            ? [
                points([
                  {
                    name: 'one data set',
                    x: Array.from(r.perRepeat.trueError),
                    y: Array.from(r.perRepeat[pick.key]),
                    colour: slot(pick.slot),
                    size: 5,
                    opacity: 0.45 * opacity,
                  },
                ]),
                points([
                  {
                    name: 'mean over data sets',
                    x: [truth],
                    y: [r.summary[pick.key].mean],
                    colour: t.fg,
                    size: 10,
                    opacity,
                  },
                ]),
              ]
            : []),
        ],
        {
          figure: fig,
          title: pick.label,
          aspect: 'equal',
          x: { label: 'true error of the final model', limits: RANGE },
          y: { label: 'estimate', limits: RANGE },
        },
      ),
    [r, pick, truth, slot, t, opacity],
  )
  const buildBias = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'no error',
              x: [-0.5, ESTIMATES.length - 0.5],
              y: [0, 0],
              colour: t.muted,
              dash: 'dashed',
              width: 1,
            },
            ...(r !== null
              ? ESTIMATES.map((e, i) => ({
                  name: `${e.label} ± 1 sd`,
                  x: [i, i],
                  y: [r.summary[e.key].bias - r.summary[e.key].sd, r.summary[e.key].bias + r.summary[e.key].sd],
                  colour: slot(e.slot),
                }))
              : []),
          ]),
          ...(r !== null
            ? ESTIMATES.map((e, i) =>
                points([
                  {
                    name: `${e.label}, bias`,
                    x: [i],
                    y: [r.summary[e.key].bias],
                    colour: e.key === pick.key ? t.fg : slot(e.slot),
                    opacity,
                  },
                ]),
              )
            : []),
        ],
        {
          figure: fig,
          title: 'bias ± 1 sd over data sets',
          x: {
            label: 'estimate',
            limits: [-0.5, ESTIMATES.length - 0.5],
            ticks: { interval: 1 },
            format: (x) => (Number.isInteger(x) ? (ESTIMATES[x]?.short ?? '') : ''),
          },
          y: { label: 'estimate minus true error' },
        },
      ),
    [r, pick, slot, t, opacity],
  )
  const readouts =
    r !== null
      ? [
          { label: 'data sets', value: String(r.perRepeat.trueError.length) },
          { label: 'mean true error', value: fmt(truth) },
          ...ESTIMATES.map((e) => ({
            label: `${e.label}: mean, bias, sd`,
            value: `${fmt(r.summary[e.key].mean)}, ${fmt(r.summary[e.key].bias)}, ${fmt(r.summary[e.key].sd)}`,
          })),
        ]
      : [
          {
            label: 'status',
            value: job.phase === 'error' ? String(job.error) : `computing… ${Math.round(100 * job.progress)}%`,
          },
        ]
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Four estimates against the true error over many data sets"
      controls={
        <>
          <Select
            label="estimate in the scatter"
            value={shown}
            options={SHOWN_OPTIONS}
            onChange={(s) => set({ shown: s })}
          />
          <NumberField
            label="data sets"
            value={repeats}
            onChange={(x) => set({ repeats: x })}
            min={10}
            max={1000}
            integer
            ladder={[50, 100, 200, 500]}
          />
          <Select label="learner" value={learner} options={LEARNERS} onChange={(l) => set({ learner: l })} />
        </>
      }
      readouts={readouts}
      caption={`Each data set has 100 points of $y = \\sin(\\pi x) + 0.3\\varepsilon$ with $x$ uniform on $[-1, 1]$: 75 development rows and 25 test rows. On the development rows a penalty is chosen from 25 values ($10^{-4}$ to $10^4$) by shuffled 10-fold cross-validation and the fit at the minimum is the final model. Its true error is measured on ${FRESH.toLocaleString('en-GB')} fresh points. Left: the estimate chosen in the menu against the truth, one point per data set; the grey dashed diagonal is a perfect estimate, and the large ink point is the mean over data sets. Points below the diagonal are optimistic. The truth varies little across data sets; the estimates vary far more. Right: each estimate's bias, its mean minus the true error, with ±1 standard deviation of its error on one data set (training error orange, best cross-validation score blue, nested cross-validation and test set green; the estimate in the scatter in ink). The training error and the best cross-validation score sit below zero; nested cross-validation and the test set sit near it, the test set with the widest spread. The study takes about 20 seconds for 200 data sets and runs in the background.`}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" square build={buildScatter} />
        <ResponsiveChart className="min-w-0" square build={buildBias} />
      </div>
    </FigureFrame>
  )
}
