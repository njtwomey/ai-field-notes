import { useCallback, useMemo } from 'react'
import { cartesian, lines, referenceLines, segments } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, useSettled } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { defineEstimator, requireVerb, rowsOf, type LearnData } from 'omai-engine/learn'
import { gridSearchCV, kFold, oneStandardErrorRule } from 'omai-engine/learn/model-selection'
import { linearModel, ridgeLoo } from 'omai-engine/linear'
import { meanSquaredError } from 'omai-engine/metrics'
import { Generator, keyFromPath } from 'omai-engine/random'
import { mean, std } from 'omai-engine/stats'
import { fromStorage, type TensorLike } from 'omai-engine/tensor'

const D = 20
const NOISE_SD = 2
const TEST = 20000
/** True coefficients 2 · 0.75^(j−1): every input matters, most only a little. */
const BETA = Array.from({ length: D }, (_, j) => 2 * 0.75 ** j)
/** 25 penalties, log-spaced from 0.1 to 1000. */
const LAMBDAS = Array.from({ length: 25 }, (_, i) => Number((10 ** (-1 + (i * 4) / 24)).toPrecision(3)))

/** The hyperparameters of `ridge`. */
interface RidgeHyper {
  readonly l2: number
}

/**
 * Ridge regression with penalty `l2` on the summed squared error (scikit-learn's `Ridge(alpha=l2)`). omai's
 * `linearModel` scales its penalty per sample, so each fit uses alpha = l2 / n for the n rows it is given.
 */
const ridge = defineEstimator(
  {
    name: 'ridge',
    kind: 'regressor',
    fit: (data: LearnData, h: RidgeHyper, options) =>
      linearModel({ family: 'gaussian', alpha: h.l2 / rowsOf(data.x) }).fit(data, { ...options, explain: false })
        .params,
    methods: (params, h: RidgeHyper) => {
      const predict = requireVerb(linearModel({ family: 'gaussian', alpha: h.l2 }).revive(params), 'predict', 'ridge')
      return { predict: (x: TensorLike) => predict(x), nFeaturesIn: D }
    },
  },
  { l2: 1 },
)

/** rows of x ~ N(0, I_20) and y = xᵀβ + ε with ε ~ N(0, 2²), from the keys `[...path, 'x']` and `[...path, 'e']`. */
function draw(path: readonly (string | number)[], rows: number) {
  const x = Float64Array.from(new Generator(keyFromPath(0, ...path, 'x')).normal([rows, D]).data)
  const e = new Generator(keyFromPath(0, ...path, 'e')).normal([rows]).data
  const y = Float64Array.from({ length: rows }, (_, i) => {
    let v = NOISE_SD * e[i]
    for (let j = 0; j < D; j++) v += x[i * D + j] * BETA[j]
    return v
  })
  return { x, y, data: { x: fromStorage(x, [rows, D], 'float64'), y: fromStorage(y, [rows], 'float64') } }
}

const argmin = (a: readonly number[]) => a.indexOf(Math.min(...a))

type Inputs = { seed: number; n: number; folds: number }

/** K-fold CV with standard errors, the one-standard-error choice, closed-form LOO and GCV, and the true errors. */
function study({ seed, n, folds }: Inputs) {
  const s = `ridge-penalty/${seed}`
  const train = draw([s, 'train'], n)
  const test = draw(['ridge-penalty', 'test'], TEST).data
  // Every penalty is cross-validated on the same folds.
  const search = gridSearchCV(ridge, { l2: LAMBDAS }, train.data, {
    cv: kFold(folds, { shuffle: true }),
    scoring: 'neg_mean_squared_error',
    refit: false,
    key: keyFromPath(0, s, 'folds'),
  })
  const foldErrors = (search.splitTestScores.neg_mean_squared_error ?? []).map((f) => f.map((v) => -v))
  const cv = foldErrors.map((f) => mean(f))
  // The standard error of each mean: the sample standard deviation over the K folds over √K.
  const se = foldErrors.map((f) => std(f, { ddof: 1 }) / Math.sqrt(f.length))
  const best = argmin(cv)
  // The simplest penalty within one standard error of the best: larger λ is simpler.
  const oneSeIndex = oneStandardErrorRule(
    cv.map((v) => -v),
    se,
    { complexity: LAMBDAS.map((l) => -l) },
  )
  // Closed-form leave-one-out and GCV over the penalties, with an unpenalised intercept.
  const smoother = ridgeLoo(train.data, LAMBDAS)
  const truth = LAMBDAS.map((l2) => {
    const predict = requireVerb(ridge.with({ l2 }).fit(train.data), 'predict', 'RidgePenaltyCv')
    return meanSquaredError(test.y, predict(test.x)).estimate.value
  })
  return {
    cv,
    se,
    cvBest: LAMBDAS[best],
    oneSe: LAMBDAS[oneSeIndex],
    threshold: cv[best] + se[best],
    loo: [...smoother.loo],
    looBest: smoother.bestLoo,
    gcv: [...smoother.gcv],
    gcvBest: smoother.bestGcv,
    truth,
  }
}

/** 10-fold CV with standard errors, leave-one-out and GCV for a ridge penalty, beside the true error. */
export function RidgePenaltyCv() {
  const t = useTokens()
  const { values, set } = useParams({ seed: 1, n: 50, folds: 10 })
  const { seed, n, folds } = values
  const latest = useMemo<Inputs>(() => ({ seed, n, folds }), [seed, n, folds])
  const settled = useSettled(latest)
  const stale = settled !== latest
  const r = useMemo(() => study(settled), [settled])
  const view = useMemo(() => {
    const at = (l: number) => LAMBDAS.indexOf(l)
    const truthBest = LAMBDAS[argmin(r.truth)]
    const bars = LAMBDAS.map((l, i) => ({ from: [l, r.cv[i] - r.se[i]] as const, to: [l, r.cv[i] + r.se[i]] as const }))
    return { at, truthBest, bars }
  }, [r])
  const opacity = stale ? 0.4 : 1
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          segments(view.bars, { name: '$\\pm 1$ SE', colour: t.tab0, opacity }),
          lines([
            { name: `${settled.folds}-fold CV`, x: LAMBDAS, y: r.cv, colour: t.tab0, markers: true, opacity },
            { name: 'leave-one-out', x: LAMBDAS, y: r.loo, colour: t.tab1, opacity },
            { name: 'GCV', x: LAMBDAS, y: r.gcv, colour: t.tab2, dash: 'dashed', opacity },
            { name: 'true error', x: LAMBDAS, y: r.truth, colour: t.fg, opacity },
          ]),
          referenceLines(
            { y: [{ value: r.threshold, label: 'CV min + 1 SE' }], x: [{ value: r.oneSe, label: '1-SE choice' }] },
            { colour: t.muted, dash: 'dashed' },
          ),
          referenceLines({ x: [{ value: r.cvBest, label: 'CV min' }] }, { colour: t.tab0, dash: 'dashed' }),
        ],
        {
          figure: fig,
          x: { label: 'ridge penalty $\\lambda$', scale: 'log' },
          y: { label: 'mean squared error' },
        },
      ),
    [r, view, settled.folds, t, opacity],
  )
  const chosen = (label: string, l: number) => ({
    label,
    value: `λ = ${formatNumber(l)}, true error ${formatNumber(r.truth[view.at(l)])}`,
  })
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Three cross-validation curves for one ridge penalty"
      controls={
        <>
          <NumberField
            label="data set (seed)"
            value={seed}
            onChange={(x) => set({ seed: x })}
            min={1}
            max={999}
            integer
            ladder={[1, 2, 3, 4]}
          />
          <NumberField
            label="training rows $n$"
            value={n}
            onChange={(x) => set({ n: x })}
            min={30}
            max={200}
            integer
            ladder={[30, 50, 100, 200]}
          />
          <NumberField
            label="folds $K$"
            value={folds}
            onChange={(x) => set({ folds: x })}
            min={2}
            max={20}
            integer
            ladder={[5, 10, 20]}
          />
        </>
      }
      readouts={[
        chosen('$K$-fold minimum', r.cvBest),
        chosen('leave-one-out minimum', r.looBest),
        chosen('GCV minimum', r.gcvBest),
        chosen('one-standard-error rule', r.oneSe),
        chosen('best possible', view.truthBest),
      ]}
      caption={`Ridge regression on $n$ rows of 20 standard-normal inputs, with true coefficients $2 \\cdot 0.75^{j-1}$ and noise of standard deviation 2. Curves over 25 penalties: $K$-fold cross-validation (blue) with bars of $\\pm 1$ standard error (the standard deviation of the $K$ fold errors over $\\sqrt{K}$), leave-one-out cross-validation (orange) and generalised cross-validation (green dashed; both in closed form from the ridge hat matrix; refitting $n$ times gives the same leave-one-out numbers), and the true error (ink) of the ridge fit to all $n$ rows, measured on ${TEST} fresh rows. The estimates differ most at small $\\lambda$, where the fit has most effective parameters, and their minima fall close together. The grey dashed horizontal line is the one-standard-error threshold, the $K$-fold minimum plus its standard error; the one-standard-error rule picks the largest $\\lambda$ whose $K$-fold error lies under it (grey dashed vertical line), and the blue dashed vertical line marks the $K$-fold minimum. Change the seed to see how far each chosen $\\lambda$, and the true best $\\lambda$, move between data sets.`}
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.3} build={build} />
    </FigureFrame>
  )
}
