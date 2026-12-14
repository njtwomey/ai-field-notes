import { useCallback, useMemo } from 'react'
import { cartesian, lines, points, referenceLines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  ResponsiveChart,
  Toggle,
  useParams,
  useTokens,
  useSettled,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { kNeighboursRegressor, requireVerb, type Estimator } from 'omai-engine/learn'
import { crossValidate, kFold } from 'omai-engine/learn/model-selection'
import { linearModel } from 'omai-engine/linear'
import { meanSquaredError } from 'omai-engine/metrics'
import { Generator, keyFromPath } from 'omai-engine/random'
import { pearson } from 'omai-engine/stats'
import { fromStorage } from 'omai-engine/tensor'

const TEST = 5000
const LEARNERS = ['least squares', '10-nearest neighbours'] as const
type Learner = (typeof LEARNERS)[number]
const LEARNER_OPTIONS = LEARNERS.map((l) => ({ value: l, label: l }))

/** y = x₁ + … + x₅ + ε with standard-normal inputs and noise; the other p − 5 inputs are irrelevant. */
function targets(x: Float64Array, e: Float64Array, rows: number, p: number) {
  return Float64Array.from({ length: rows }, (_, i) => {
    let v = e[i]
    for (let j = 0; j < Math.min(5, p); j++) v += x[i * p + j]
    return v
  })
}

/** A seed path for `keyFromPath`. */
type Path = readonly (string | number)[]

const normals = (path: Path, shape: number[]) =>
  Float64Array.from(new Generator(keyFromPath(0, 'what-cv-estimates', ...path)).normal(shape).data)

function inputs(path: Path, rows: number, p: number) {
  return normals([...path, 'x'], [rows, p])
}

type Inputs = { learner: Learner; n: number; p: number; replicates: number; fixedX: boolean }

/** The 10-fold CV estimate and the conditional error of the fitted model on each replicate data set. */
function study({ learner, n, p, replicates, fixedX }: Inputs) {
  const testX = inputs(['test'], TEST, p)
  const testY = targets(testX, normals(['test-noise'], [TEST]), TEST, p)
  const test = { x: fromStorage(testX, [TEST, p], 'float64'), y: fromStorage(testY, [TEST], 'float64') }
  const designX = inputs(['design'], n, p)
  const est: Estimator =
    learner === 'least squares'
      ? linearModel({ family: 'gaussian', alpha: 0, fitIntercept: false })
      : kNeighboursRegressor({ nNeighbors: 10, algorithm: 'kd-tree' })
  const out = { cv: [] as number[], err: [] as number[] }
  for (let r = 0; r < replicates; r++) {
    const x = fixedX ? designX : inputs([r], n, p)
    const e = normals([r, 'noise'], [n])
    const data = { x: fromStorage(x, [n, p], 'float64'), y: fromStorage(targets(x, e, n, p), [n], 'float64') }
    const cv = crossValidate(est, data, {
      cv: kFold(10, { shuffle: true }),
      scoring: 'neg_mean_squared_error',
      key: keyFromPath(0, 'what-cv-estimates', r, 'cv'),
    })
    const predict = requireVerb(est.fit(data), 'predict', 'CvAgainstConditionalError')
    out.cv.push(-cv.mean.neg_mean_squared_error)
    out.err.push(meanSquaredError(test.y, predict(test.x)).estimate.value)
  }
  return out
}

/** The 10-fold cross-validation estimate against the conditional error of the fitted model, over replicate data sets. */
export function CvAgainstConditionalError() {
  const t = useTokens()
  const { values, set } = useParams({
    learner: 'least squares' as Learner,
    n: 100,
    p: 20,
    replicates: 100,
    fixedX: false as boolean,
  })
  const { learner, n, p, replicates, fixedX } = values
  const latest = useMemo<Inputs>(() => ({ learner, n, p, replicates, fixedX }), [learner, n, p, replicates, fixedX])
  const settled = useSettled(latest)
  const stale = settled !== latest
  const { cv, err } = useMemo(() => study(settled), [settled])
  const view = useMemo(() => {
    const all = [...cv, ...err]
    const lo = Math.min(...all)
    const hi = Math.max(...all)
    const average = err.reduce((a, b) => a + b, 0) / err.length
    const pad = Math.max(0.01, 0.08 * (hi - lo))
    // One range for both axes, so with an equal aspect the box shrinks to a square instead of widening x below zero;
    // extra room on top keeps the Err label clear of the highest point.
    const range: [number, number] = [Math.max(0, lo - pad), hi + 2 * pad]
    return { diag: [lo, hi], average, range, r: pearson(err, cv).statistic }
  }, [cv, err])
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'estimate = $\\mathrm{Err}_D$',
              x: view.diag,
              y: view.diag,
              colour: t.muted,
              dash: 'dashed',
              width: 1,
            },
          ]),
          referenceLines({ x: [{ value: view.average, label: 'Err' }] }, { colour: t.fg, dash: 'dashed' }),
          points([{ name: 'replicate data sets', x: err, y: cv, colour: t.tab0, opacity: stale ? 0.4 : 1 }]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          adjustable: 'box',
          x: { label: 'conditional error $\\mathrm{Err}_D$ (fresh test set)', limits: view.range },
          y: { label: '10-fold CV estimate', limits: view.range },
        },
      ),
    [view, cv, err, t, stale],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Cross-validation against the error of the model at hand"
      controls={
        <>
          <Select label="learner" value={learner} options={LEARNER_OPTIONS} onChange={(l) => set({ learner: l })} />
          <NumberField
            label="training rows $n$"
            value={n}
            onChange={(x) => set({ n: x })}
            min={30}
            max={400}
            integer
            ladder={[50, 100, 200]}
          />
          <NumberField
            label="inputs $p$"
            value={p}
            onChange={(x) => set({ p: x })}
            min={5}
            max={60}
            integer
            ladder={[5, 20, 40]}
          />
          <NumberField
            label="replicate data sets"
            value={replicates}
            onChange={(x) => set({ replicates: x })}
            min={20}
            max={400}
            integer
            ladder={[50, 100, 200]}
          />
          <Toggle label="same inputs in every replicate" value={fixedX} onChange={(b) => set({ fixedX: b })} />
        </>
      }
      readouts={[
        { label: 'correlation of CV with $\\mathrm{Err}_D$', value: formatNumber(view.r) },
        { label: 'average $\\mathrm{Err}_D$', value: formatNumber(view.average) },
        { label: 'average CV', value: formatNumber(cv.reduce((a, b) => a + b, 0) / cv.length) },
      ]}
      caption={`Each blue point is one training set of $n$ rows from the same distribution: $y$ is the sum of the first five of $p$ standard-normal inputs plus unit noise. Horizontal: the conditional error $\\mathrm{Err}_D$ of the model fitted to that training set, measured on ${TEST} fresh rows. Vertical: its 10-fold cross-validation estimate. The ink dashed vertical line is the average of $\\mathrm{Err}_D$ over the replicates, an estimate of the expected error $\\mathrm{Err}$. Points on the grey dashed diagonal would be exact. The cloud is taller than it is wide and does not lie along the diagonal: the estimate varies more than the error it is meant to track, and its correlation with that error is near zero. With "same inputs in every replicate" only the noise is redrawn; for least squares the correlation is then exactly zero in expectation.`}
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.3} build={build} />
    </FigureFrame>
  )
}
