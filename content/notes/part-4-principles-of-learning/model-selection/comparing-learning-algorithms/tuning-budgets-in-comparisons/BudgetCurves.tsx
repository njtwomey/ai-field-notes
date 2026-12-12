import { useCallback, useMemo, useState } from 'react'
import { band, cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useJob, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import type { Budgets, BudgetsInput } from '../_shared/tuning-budgets.stage'

const fmt = (v: number) => (Number.isFinite(v) ? formatNumber(Number(v.toPrecision(3))) : '—')
const POOL = 30
const FRESH = 1000
const SEARCHES = 300

/** The last result a job finished with, kept while a new one runs. */
function useLastResult<R>(result: R | undefined): R | undefined {
  const [held, setHeld] = useState<R | undefined>(result)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

/**
 * Random search on two learners with the same data: the test error of the configuration a search of b trials selects,
 * as a function of b, from a pool of trials scored once (computed in the stage worker). The two budgets are draggable.
 */
export function BudgetCurves() {
  const tk = useTokens()
  const [n, setN] = useState(150)
  const [knnBudget, setKnnBudget] = useState(30)
  const [svmBudget, setSvmBudget] = useState(2)
  const stages = useMemo(
    () => [
      contentStage<undefined, Budgets>({
        name: 'searching',
        module: 'comparing-learning-algorithms/_shared/tuning-budgets',
        fn: 'tuningBudgets',
        input: (): BudgetsInput => ({ n, pool: POOL, fresh: FRESH, searches: SEARCHES }),
      }),
    ],
    [n],
  )
  const job = useJob<Budgets>({ stages, inputs: [stages] })
  const view = useLastResult(job.phase === 'done' ? job.result : undefined)
  const stale = job.phase === 'running'
  const atKnn = view?.knn.mean[knnBudget - 1] ?? NaN
  const atSvm = view?.svm.mean[svmBudget - 1] ?? NaN
  const build = useCallback(
    (fig: Figure) => {
      const opacity = stale ? 0.4 : 1
      return cartesian(
        view === undefined
          ? []
          : [
              band([
                {
                  name: 'k-NN, 10–90%',
                  x: view.budgets,
                  lower: view.knn.lo,
                  upper: view.knn.hi,
                  colour: tk.tab0,
                  opacity: 0.15,
                },
                {
                  name: 'SVM, 10–90%',
                  x: view.budgets,
                  lower: view.svm.lo,
                  upper: view.svm.hi,
                  colour: tk.tab1,
                  opacity: 0.15,
                },
              ]),
              lines([
                { name: 'k-NN', x: view.budgets, y: view.knn.mean, colour: tk.tab0, opacity },
                { name: 'SVM', x: view.budgets, y: view.svm.mean, colour: tk.tab1, opacity },
                {
                  name: 'k-NN, expected best CV error',
                  x: view.budgets,
                  y: view.dodge.knn,
                  colour: tk.tab0,
                  dash: 'dashed',
                  opacity,
                },
                {
                  name: 'SVM, expected best CV error',
                  x: view.budgets,
                  y: view.dodge.svm,
                  colour: tk.tab1,
                  dash: 'dashed',
                  opacity,
                },
              ]),
            ],
        {
          figure: fig,
          x: {
            label: 'random-search trials b',
            limits: [1, POOL],
            format: (v) => (Number.isInteger(v) ? String(v) : ''),
          },
          y: { label: 'test error of the selected configuration' },
        },
      )
    },
    [view, stale, tk],
  )
  const clampBudget = (v: number) => Math.min(POOL, Math.max(1, Math.round(v)))
  const status = job.phase === 'running' ? ' (Scoring the pools…)' : ''
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The winner depends on the tuning budget"
      caption={`Two learners tuned by random search on the same n training rows (five standard-normal inputs; the class depends on the radius in the first two). k-nearest neighbours tunes k on a log scale from 1 to 100; the RBF support vector machine tunes C and the kernel lengthscale on log scales. Each learner has a pool of ${POOL} random configurations, scored once by 5-fold cross-validation and once on ${FRESH} fresh rows. A search with b trials draws b configurations from the pool and keeps the one with the lowest cross-validation error; the curve is the mean of its fresh-data error over ${SEARCHES} searches, the band its 10th to 90th percentiles. The dashed curves are Dodge and colleagues' expected best cross-validation error of b trials, computed from the same pools by the formula above. Drag the two vertical lines to give each learner its budget.${status}`}
      controls={
        <>
          <NumberField
            label="training rows n"
            value={n}
            onChange={setN}
            min={60}
            max={400}
            integer
            ladder={[100, 150, 300]}
            slider={false}
          />
          <NumberField
            label="trials for k-NN"
            value={knnBudget}
            onChange={setKnnBudget}
            min={1}
            max={POOL}
            integer
            ladder={[1, 5, 30]}
            slider={false}
          />
          <NumberField
            label="trials for the SVM"
            value={svmBudget}
            onChange={setSvmBudget}
            min={1}
            max={POOL}
            integer
            ladder={[1, 5, 30]}
            slider={false}
          />
        </>
      }
      readouts={[
        { label: `expected test error, k-NN, ${knnBudget} trials`, value: fmt(atKnn) },
        { label: `expected test error, SVM, ${svmBudget} trials`, value: fmt(atSvm) },
        { label: 'looks better', value: view === undefined ? '—' : atKnn < atSvm ? 'k-NN' : 'SVM' },
        { label: 'expected best CV error at 30 trials, k-NN', value: fmt(view?.dodge.knn[POOL - 1] ?? NaN) },
        { label: 'expected best CV error at 30 trials, SVM', value: fmt(view?.dodge.svm[POOL - 1] ?? NaN) },
        { label: 'equal budgets, k-NN, 30 trials', value: fmt(view?.knn.mean[POOL - 1] ?? NaN) },
        { label: 'equal budgets, SVM, 30 trials', value: fmt(view?.svm.mean[POOL - 1] ?? NaN) },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 280}
        narrowAspect={1.3}
        build={build}
        overlay={
          <>
            <DraggableLine
              axis="x"
              value={knnBudget}
              onChange={(v) => setKnnBudget(clampBudget(v))}
              min={1}
              max={POOL}
              step={1}
              label="k-NN"
              colour={tk.tab0}
            />
            <DraggableLine
              axis="x"
              value={svmBudget}
              onChange={(v) => setSvmBudget(clampBudget(v))}
              min={1}
              max={POOL}
              step={1}
              label="SVM"
              colour={tk.tab1}
            />
          </>
        }
      />
    </FigureFrame>
  )
}
