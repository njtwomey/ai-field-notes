import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, useSettled } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { randomForestClassifier } from 'omai-engine/ensembles'
import { crossValidate, kFold } from 'omai-engine/learn/model-selection'
import { accuracyScore } from 'omai-engine/metrics'
import { Generator, keyFromPath } from 'omai-engine/random'
import { fromStorage } from 'omai-engine/tensor'

const FEATURES = 5
const TEST = 4000

/** Five standard-normal inputs; the label is 1 when x₁ + x₂ + x₁x₃ plus unit noise is positive. */
function draw(path: readonly (string | number)[], rows: number) {
  const x = new Generator(keyFromPath(0, ...path, 'x')).normal([rows, FEATURES]).data
  const e = new Generator(keyFromPath(0, ...path, 'e')).normal([rows]).data
  const y = Float64Array.from({ length: rows }, (_, i) => {
    const r = i * FEATURES
    return x[r] + x[r + 1] + x[r] * x[r + 2] + e[i] > 0 ? 1 : 0
  })
  return { x: fromStorage(Float64Array.from(x), [rows, FEATURES], 'float64'), y: fromStorage(y, [rows], 'float64') }
}

type Inputs = { n: number; trees: number; replicates: number }

/** The true, out-of-bag and 5-fold CV errors of the forest on each replicate data set. */
function study({ n, trees, replicates }: Inputs) {
  const test = draw(['oob-cv', 'test'], TEST)
  const forest = randomForestClassifier({ nEstimators: trees })
  return Array.from({ length: replicates }, (_, r) => {
    const data = draw(['oob-cv', r], n)
    const model = forest.fit(data, { key: keyFromPath(0, 'oob-cv', r, 'fit') })
    const cv = crossValidate(forest, data, {
      cv: kFold(5, { shuffle: true }),
      scoring: 'accuracy',
      key: keyFromPath(0, 'oob-cv', r, 'cv'),
    })
    return {
      truth: 1 - accuracyScore(test.y, model.predict(test.x)).estimate.value,
      oob: 1 - (model.params.oobScore ?? NaN),
      cv: 1 - cv.mean.accuracy,
    }
  })
}

/** The out-of-bag error of a random forest and its 5-fold cross-validation error, each beside the true error. */
export function OutOfBagAgainstCv() {
  const t = useTokens()
  const { values, set } = useParams({ n: 100, trees: 30, replicates: 6 })
  const { n, trees, replicates } = values
  const latest = useMemo<Inputs>(() => ({ n, trees, replicates }), [n, trees, replicates])
  const settled = useSettled(latest)
  const stale = settled !== latest
  const rows = useMemo(() => study(settled), [settled])
  const view = useMemo(() => {
    const avg = (f: (r: (typeof rows)[number]) => number) => rows.reduce((a, r) => a + f(r), 0) / rows.length
    const all = rows.flatMap((r) => [r.truth, r.oob, r.cv])
    const lo = Math.min(...all)
    const hi = Math.max(...all)
    const pad = Math.max(0.01, 0.08 * (hi - lo))
    return {
      diag: [lo, hi],
      // One range for both axes, so with an equal aspect the box shrinks to a square instead of widening x below zero.
      range: [Math.max(0, lo - pad), Math.min(1, hi + pad)] as [number, number],
      truth: rows.map((r) => r.truth),
      oob: rows.map((r) => r.oob),
      cv: rows.map((r) => r.cv),
      mean: { truth: avg((r) => r.truth), oob: avg((r) => r.oob), cv: avg((r) => r.cv) },
    }
  }, [rows])
  const opacity = stale ? 0.4 : 1
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'estimate = truth', x: view.diag, y: view.diag, colour: t.muted, dash: 'dashed', width: 1 }]),
          points([{ name: 'out-of-bag', x: view.truth, y: view.oob, colour: t.tab0, opacity }]),
          points([{ name: '5-fold CV', x: view.truth, y: view.cv, colour: t.tab1, opacity }]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          adjustable: 'box',
          x: { label: 'true error (fresh test set)', limits: view.range },
          y: { label: 'estimated error', limits: view.range },
        },
      ),
    [view, t, opacity],
  )
  return (
    <FigureFrame
      readouts={[
        { label: 'true error', value: formatNumber(view.mean.truth), group: 'mean over replicates' },
        { label: 'out-of-bag', value: formatNumber(view.mean.oob), group: 'mean over replicates' },
        { label: '5-fold CV', value: formatNumber(view.mean.cv), group: 'mean over replicates' },
        { label: 'out-of-bag', value: '1', group: 'forests fitted per estimate' },
        { label: '5-fold CV', value: '5', group: 'forests fitted per estimate' },
      ]}
      width="fill"
      height="auto"
      title="Out-of-bag error against cross-validation"
      controls={
        <>
          <NumberField
            label="training rows n"
            value={n}
            onChange={(x) => set({ n: x })}
            min={40}
            max={400}
            integer
            ladder={[50, 100, 200, 400]}
          />
          <NumberField
            label="trees B"
            value={trees}
            onChange={(x) => set({ trees: x })}
            min={5}
            max={200}
            integer
            ladder={[10, 30, 100]}
          />
          <NumberField
            label="replicate data sets"
            value={replicates}
            onChange={(x) => set({ replicates: x })}
            min={2}
            max={30}
            integer
            ladder={[4, 6, 16]}
          />
        </>
      }
      caption={`A random forest of $B$ trees classifies points whose label depends on three of five inputs, with noise. Each replicate data set gives one point per estimator: its true error on ${TEST} fresh points (horizontal) against the out-of-bag error from the one fitted forest (blue), and against 5-fold cross-validation (orange), which fits five more forests (vertical). Points on the grey dashed diagonal are exact. Both estimators scatter about as widely around the truth and track it poorly from data set to data set. With few trees the out-of-bag error is pessimistic, because each point is predicted by only about $0.37B$ trees.`}
    >
      <div className="flex flex-col gap-3">
        <ResponsiveChart aspect={720 / 280} narrowAspect={1.3} build={build} />
      </div>
    </FigureFrame>
  )
}
