import { useCallback, useMemo } from 'react'
import { cartesian, lines, points, referenceLines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, Select, useJob, useParams, useTokens } from 'omai-render/react'
import { contentStage } from '@/workers/stage'
import { fmt, ReadoutGroups, segmentCurve, useLastResult, type Segment } from '../_shared/figure'
import type { NestedInput, NestedRow } from './nested-intervals.stage'
import { LEARNERS, TEST } from './problem'

const PANEL = 300
const LEVEL = 0.9
type Learner = (typeof LEARNERS)[number]
const LEARNER_OPTIONS = LEARNERS.map((l) => ({ value: l, label: l }))
const NO_ROWS: NestedRow[] = []

/**
 * Naive and nested cross-validation intervals (Bates, Hastie and Tibshirani, 2024) on the same replicate data sets,
 * against the conditional error of the model fitted to each and the expected error. The study runs in the stage
 * worker.
 */
export function NestedIntervals() {
  const t = useTokens()
  const { values, set } = useParams({
    learner: 'least squares' as Learner,
    n: 100,
    p: 20,
    folds: 5,
    repetitions: 5,
    replicates: 50,
  })
  const { learner, n, p, folds, repetitions, replicates } = values
  const stages = useMemo(
    () => [
      contentStage<undefined, NestedRow[]>({
        name: 'nested cross-validation',
        module: 'variance-of-cross-validation-estimates/nested-intervals',
        fn: 'nestedIntervals',
        input: (): NestedInput => ({ learner, n, p, folds, repetitions, replicates, level: LEVEL }),
      }),
    ],
    [learner, n, p, folds, repetitions, replicates],
  )
  const job = useJob<NestedRow[]>({ stages, inputs: [stages] })
  const rows = useLastResult(job.phase === 'done' ? job.result : undefined) ?? NO_ROWS
  const stale = job.phase === 'running'
  const view = useMemo(() => {
    const sorted = [...rows].sort((a, b) => a.err - b.err)
    const mean = (f: (r: NestedRow) => number) => rows.reduce((a, r) => a + f(r), 0) / rows.length
    const average = mean((r) => r.err)
    const covers = (i: readonly [number, number], target: number) => i[0] <= target && target <= i[1]
    const panel = (key: 'naive' | 'nested') => {
      const bars: Segment[] = sorted.map((r, i) => ({ from: [i, r[key][0]], to: [i, r[key][1]] }))
      return {
        hit: bars.filter((_, i) => covers(sorted[i][key], sorted[i].err)),
        miss: bars.filter((_, i) => !covers(sorted[i][key], sorted[i].err)),
        conditional: mean((r) => +covers(r[key], r.err)),
        expected: mean((r) => +covers(r[key], average)),
        width: mean((r) => r[key][1] - r[key][0]),
      }
    }
    const ends = rows.flatMap((r) => [r.naive[0], r.naive[1], r.nested[0], r.nested[1], r.err])
    const lo = ends.length > 0 ? Math.min(...ends) : 0
    const hi = ends.length > 0 ? Math.max(...ends) : 1
    return {
      average,
      index: sorted.map((_, i) => i),
      err: sorted.map((r) => r.err),
      naive: panel('naive'),
      nested: panel('nested'),
      inflation: mean((r) => r.inflation),
      bias: mean((r) => r.bias),
      range: [lo - 0.05 * (hi - lo), hi + 0.05 * (hi - lo)] as [number, number],
    }
  }, [rows])
  const opacity = stale ? 0.4 : 1
  const panel = useCallback(
    (which: 'naive' | 'nested', title: string) => (fig: Figure) =>
      cartesian(
        [
          lines([
            ...(view[which].hit.length > 0
              ? [{ name: 'interval covers Err_D', ...segmentCurve(view[which].hit), colour: t.tab0, width: 2, opacity }]
              : []),
            ...(view[which].miss.length > 0
              ? [
                  {
                    name: 'interval misses Err_D',
                    ...segmentCurve(view[which].miss),
                    colour: t.tab1,
                    width: 2,
                    opacity,
                  },
                ]
              : []),
          ]),
          ...(view.index.length > 0
            ? [
                points([{ name: 'Err_D', x: view.index, y: view.err, colour: t.fg, size: 4, opacity }]),
                referenceLines({ y: [{ value: view.average, label: 'Err' }] }, { colour: t.fg, dash: 'dashed' }),
              ]
            : []),
        ],
        {
          figure: fig,
          title,
          x: {
            label: 'replicate data set, sorted by Err_D',
            format: (x) => (Number.isInteger(x) ? String(x) : ''),
          },
          y: { label: 'mean squared error', limits: view.range },
        },
      ),
    [view, t, opacity],
  )
  const buildNaive = useMemo(() => panel('naive', 'naive intervals'), [panel])
  const buildNested = useMemo(() => panel('nested', 'nested cross-validation intervals'), [panel])
  const status = job.phase === 'running' ? ` (computing, ${Math.round(100 * job.progress)}%)` : ''
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Nested cross-validation intervals cover their target"
      controls={
        <>
          <Select label="learner" value={learner} options={LEARNER_OPTIONS} onChange={(l) => set({ learner: l })} />
          <NumberField
            label="training rows n"
            value={n}
            onChange={(x) => set({ n: x })}
            min={30}
            max={400}
            integer
            ladder={[50, 100, 200]}
            slider={false}
          />
          <NumberField
            label="inputs p"
            value={p}
            onChange={(x) => set({ p: x })}
            min={5}
            max={60}
            integer
            ladder={[5, 20, 40]}
            slider={false}
          />
          <NumberField
            label="folds K"
            value={folds}
            onChange={(x) => set({ folds: x })}
            min={3}
            max={10}
            integer
            ladder={[3, 5, 10]}
            slider={false}
          />
          <NumberField
            label="repetitions R"
            value={repetitions}
            onChange={(x) => set({ repetitions: x })}
            min={1}
            max={50}
            integer
            ladder={[3, 5, 10, 20]}
            slider={false}
          />
          <NumberField
            label="replicate data sets"
            value={replicates}
            onChange={(x) => set({ replicates: x })}
            min={10}
            max={400}
            integer
            ladder={[50, 100, 200]}
            slider={false}
          />
        </>
      }
      caption={`The data sets of the figure above (the same n, p and seeds), with ${LEVEL * 100}% intervals from R repetitions of K-fold cross-validation. Left: the naive interval, the cross-validation estimate ± 1.645 σ/√n, with σ the standard deviation of the n held-out losses. Right: Bates, Hastie and Tibshirani's nested cross-validation interval, centred on the bias-corrected estimate, with half-width 1.645 times the square root of the estimated mean squared error of cross-validation, which is clamped between 1 and √K times the naive standard error. Each column is one data set, sorted by the conditional error Err_D of the model fitted to all n rows, measured on ${TEST} fresh rows (dots). Intervals that miss their dot take the second colour; the dashed line is the average of Err_D, an estimate of Err. Each repetition fits K(K + 1)/2 models, so large K, R or replicate counts take several seconds; the study runs in the background.`}
    >
      <div className="flex flex-col gap-3">
        <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
          <ResponsiveChart className="min-w-0" aspect={720 / PANEL} narrowAspect={360 / PANEL} build={buildNaive} />
          <ResponsiveChart className="min-w-0" aspect={720 / PANEL} narrowAspect={360 / PANEL} build={buildNested} />
        </div>
        <ReadoutGroups
          groups={[
            {
              title: `covers Err_D${status}`,
              items: [
                { label: 'naive', value: fmt(view.naive.conditional) },
                { label: 'nested', value: fmt(view.nested.conditional) },
                { label: 'nominal', value: String(LEVEL) },
              ],
            },
            {
              title: 'covers Err',
              items: [
                { label: 'naive', value: fmt(view.naive.expected) },
                { label: 'nested', value: fmt(view.nested.expected) },
              ],
            },
            {
              title: 'mean interval width',
              items: [
                { label: 'naive', value: fmt(view.naive.width) },
                { label: 'nested', value: fmt(view.nested.width) },
                { label: 'standard error inflation', value: fmt(view.inflation) },
                { label: 'bias correction', value: fmt(view.bias) },
              ],
            },
          ]}
        />
      </div>
    </FigureFrame>
  )
}
