import { useCallback, useMemo } from 'react'
import { cartesian, lines, points, referenceLines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, Select, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { kNeighboursRegressor, requireVerb, type Estimator } from 'omai-engine/learn'
import { crossValidate, kFold } from 'omai-engine/learn/model-selection'
import { linearModel } from 'omai-engine/linear'
import { meanSquaredError } from 'omai-engine/metrics'
import { keyFromPath } from 'omai-engine/random'
import { std } from 'omai-engine/stats'
import { ReadoutGroups, segmentCurve, useSettled, type Segment } from '../_shared/figure'
import { draw, LEARNERS, ROOT, TEST } from './problem'

/** The two-sided 90% normal quantile. */
const Z90 = 1.645
type Learner = (typeof LEARNERS)[number]
const LEARNER_OPTIONS = LEARNERS.map((l) => ({ value: l, label: l }))

type Inputs = { learner: Learner; n: number; p: number; folds: number; replicates: number }

/** Each replicate's CV estimate, naive standard error and conditional error. */
function study({ learner, n, p, folds, replicates }: Inputs) {
  const test = draw(['test'], TEST, p)
  const est: Estimator =
    learner === 'least squares'
      ? linearModel({ family: 'gaussian', alpha: 0, fitIntercept: false })
      : kNeighboursRegressor({ nNeighbors: 10, algorithm: 'kd-tree' })
  return Array.from({ length: replicates }, (_, r) => {
    const data = draw([r], n, p)
    const cv = crossValidate(est, data, {
      cv: kFold(folds, { shuffle: true }),
      scoring: 'neg_mean_squared_error',
      key: keyFromPath(0, ROOT, r, 'cv'),
    })
    const predict = requireVerb(est.fit(data), 'predict', 'NaiveIntervals')
    return {
      cv: -cv.mean.neg_mean_squared_error,
      // The sample standard deviation of the K fold errors (divided by K − 1).
      se: std(cv.testScores.neg_mean_squared_error ?? [], { ddof: 1 }) / Math.sqrt(folds),
      err: meanSquaredError(test.y, predict(test.x)).estimate.value,
    }
  })
}

/** Naive 90% intervals from the fold errors of K-fold cross-validation, against the errors they should cover. */
export function NaiveIntervals() {
  const t = useTokens()
  const { values, set } = useParams({
    learner: 'least squares' as Learner,
    n: 100,
    p: 20,
    folds: 10,
    replicates: 100,
  })
  const { learner, n, p, folds, replicates } = values
  const latest = useMemo<Inputs>(() => ({ learner, n, p, folds, replicates }), [learner, n, p, folds, replicates])
  const settled = useSettled(latest)
  const stale = settled !== latest
  const rows = useMemo(() => study(settled), [settled])
  const view = useMemo(() => {
    const sorted = [...rows].sort((a, b) => a.cv - b.cv)
    const average = rows.reduce((a, r) => a + r.err, 0) / rows.length
    const covers = (r: (typeof rows)[number], target: number) => Math.abs(r.cv - target) <= Z90 * r.se
    const bars: Segment[] = sorted.map((r, i) => ({ from: [i, r.cv - Z90 * r.se], to: [i, r.cv + Z90 * r.se] }))
    return {
      average,
      hit: bars.filter((_, i) => covers(sorted[i], sorted[i].err)),
      miss: bars.filter((_, i) => !covers(sorted[i], sorted[i].err)),
      index: sorted.map((_, i) => i),
      err: sorted.map((r) => r.err),
      coverConditional: rows.filter((r) => covers(r, r.err)).length / rows.length,
      coverExpected: rows.filter((r) => covers(r, average)).length / rows.length,
      spread: std(rows.map((r) => r.cv)),
      meanSe: rows.reduce((a, r) => a + r.se, 0) / rows.length,
    }
  }, [rows])
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            ...(view.hit.length > 0
              ? [{ name: 'interval covers Err_D', ...segmentCurve(view.hit), colour: t.tab0, width: 2 }]
              : []),
            ...(view.miss.length > 0
              ? [{ name: 'interval misses Err_D', ...segmentCurve(view.miss), colour: t.tab1, width: 2 }]
              : []),
          ]),
          points([{ name: 'Err_D', x: view.index, y: view.err, colour: t.fg, size: 4, opacity: stale ? 0.4 : 1 }]),
          referenceLines({ y: [{ value: view.average, label: 'Err' }] }, { colour: t.fg, dash: 'dashed' }),
        ],
        {
          figure: fig,
          x: {
            label: 'replicate data set, sorted by CV estimate',
            format: (x) => (Number.isInteger(x) ? String(x) : ''),
          },
          y: { label: 'mean squared error' },
        },
      ),
    [view, t, stale],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Naive cross-validation intervals are too narrow"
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
            min={2}
            max={20}
            integer
            ladder={[2, 5, 10, 20]}
            slider={false}
          />
          <NumberField
            label="replicate data sets"
            value={replicates}
            onChange={(x) => set({ replicates: x })}
            min={20}
            max={400}
            integer
            ladder={[50, 100, 200]}
            slider={false}
          />
        </>
      }
      caption={`Each column is one training set of n rows (y is the sum of five of p standard-normal inputs plus unit noise). The bar is the naive 90% interval CV ± 1.645·s/√K, with s the standard deviation of the K fold errors; the dot is the conditional error Err_D of the model fitted to all n rows, measured on ${TEST} fresh rows. Bars that miss their dot take the second colour of the legend. The dashed line is the average of Err_D over the replicates, an estimate of Err. A valid 90% interval misses about one replicate in ten. The naive bars miss more often, because the fold errors are positively correlated and s/√K understates the spread of CV across data sets.`}
    >
      <div className="flex flex-col gap-3">
        <ResponsiveChart aspect={720 / 280} narrowAspect={1.3} build={build} />
        <ReadoutGroups
          groups={[
            {
              title: 'coverage',
              items: [
                { label: 'covers Err_D', value: formatNumber(view.coverConditional) },
                { label: 'covers Err', value: formatNumber(view.coverExpected) },
                { label: 'nominal', value: '0.9' },
              ],
            },
            {
              title: 'standard error of CV',
              items: [
                { label: 'naive s/√K (mean)', value: formatNumber(view.meanSe) },
                { label: 'actual spread over data sets', value: formatNumber(view.spread) },
              ],
            },
          ]}
        />
      </div>
    </FigureFrame>
  )
}
