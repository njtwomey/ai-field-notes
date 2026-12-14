import { useCallback, useMemo } from 'react'
import { band, cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  useSettled,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { defineEstimator, pipeline, requireVerb, rowsOf, type LearnData } from 'omai-engine/learn'
import { crossValidate, kFold } from 'omai-engine/learn/model-selection'
import { splineFeatures } from 'omai-engine/learn/preprocessing'
import { linearModel } from 'omai-engine/linear'
import { meanSquaredError } from 'omai-engine/metrics'
import { Generator, keyFromPath } from 'omai-engine/random'
import { add, item, linspace, mean, mul, reshape, sin, std, toFlat } from 'omai-engine/tensor'

const KNOTS = 30
const FOLDS = 5
const TEST_SIZE = 4000
const LOG_MIN = -6
const LOG_MAX = 3
const LOG_LAMBDAS = Array.from({ length: 37 }, (_, i) => LOG_MIN + i * 0.25)
const GRID = toFlat(linspace(-1, 1, 201))
const GRID_ROWS = GRID.map((v) => [v])
const TRUTH = toFlat(sin(mul(GRID, Math.PI)))
const SCORE = 'neg_mean_squared_error'
const LOW = 0.01
const HIGH = 10

const fmt = (v: number) => (Number.isFinite(v) ? formatNumber(Number(v.toPrecision(3))) : '—')
const clip = (v: number) => Math.max(LOW, Math.min(HIGH, v))

/** n pairs with x uniform on [−1, 1] and y = sin(πx) + σε, from the keys `[...path, 'x']` and `[...path, 'noise']`. */
function drawTrainingSet(path: readonly (string | number)[], n: number, noise: number) {
  const xt = new Generator(keyFromPath(0, ...path, 'x')).uniform([n], -1, 1)
  const yt = add(sin(mul(xt, Math.PI)), new Generator(keyFromPath(0, ...path, 'noise')).normal([n], 0, noise))
  return { x: Float64Array.from(toFlat(xt)), y: Float64Array.from(toFlat(yt)), data: { x: reshape(xt, [n, 1]), y: yt } }
}

const splineRidge = (alpha: number) =>
  pipeline([
    ['spline', splineFeatures({ nKnots: KNOTS, degree: 3 })],
    ['ridge', linearModel({ family: 'gaussian', alpha })],
  ])

/**
 * Ridge regression on a cubic B-spline basis, ‖y − Φw‖² + λ‖w‖² with the intercept unpenalised. omai's `linearModel`
 * scales its penalty per sample, so each fit uses α = λ/n for the n rows it is given: every fold of the
 * cross-validation gets the same summed penalty.
 */
function ridgeSpline(l2: number) {
  return defineEstimator(
    {
      name: 'ridge-spline',
      kind: 'regressor',
      fit: (data: LearnData, h: { readonly l2: number }, options) =>
        splineRidge(h.l2 / rowsOf(data.x)).fit(data, { ...options, explain: false }).params,
      methods: (params, h: { readonly l2: number }) => ({
        predict: requireVerb(splineRidge(h.l2).revive(params), 'predict', 'ridgeSpline'),
        nFeaturesIn: 1,
      }),
    },
    { l2 },
  )
}

type TrainingSet = ReturnType<typeof drawTrainingSet>

/** The 5-fold training and validation errors, their standard error and the true error at every penalty. */
function validationCurve({ train, test, seed }: { train: TrainingSet; test: TrainingSet; seed: number }) {
  const rows = LOG_LAMBDAS.map((lg) => {
    const cv = crossValidate(ridgeSpline(10 ** lg), train.data, {
      cv: kFold(FOLDS, { shuffle: true }),
      key: keyFromPath(0, 'validation-curve', 'folds', seed),
      scoring: SCORE,
      returnTrainScore: true,
    })
    const validation = cv.testScores[SCORE].map((v) => -v)
    const training = item(mean((cv.trainScores?.[SCORE] ?? [NaN]).map((v) => -v)))
    const fitted = ridgeSpline(10 ** lg).fit(train.data)
    const truth = meanSquaredError(test.data.y, fitted.predict(test.data.x)).estimate.value
    // The fold standard deviation is the sample one (divided by k − 1).
    const se = item(std(validation, undefined, { ddof: 1 })) / Math.sqrt(FOLDS)
    return { training, validation: item(mean(validation)), se, truth }
  })
  const argmin = (key: 'validation' | 'truth') => rows.reduce((best, r, i) => (r[key] < rows[best][key] ? i : best), 0)
  return { rows, cvBest: argmin('validation'), trueBest: argmin('truth') }
}

/**
 * The validation curve of ridge regression on a cubic B-spline basis with 30 knots: 5-fold cross-validated training and
 * validation error against log₁₀ λ, beside the true test error of the model fitted to all n points. Right: the data and
 * the fit at the λ under the handle.
 */
export function RidgeValidationCurve() {
  const t = useTokens()
  const { values: state, set } = useParams({ logLambda: -1, n: 60, noise: 0.3, seed: 12 })

  const data = useMemo(() => {
    const train = drawTrainingSet(['validation-curve', 'train', state.seed], state.n, state.noise)
    const test = drawTrainingSet(['validation-curve', 'test', state.seed], TEST_SIZE, state.noise)
    return { train, test, seed: state.seed }
  }, [state.seed, state.n, state.noise])
  const settled = useSettled(data)
  const stale = settled !== data
  const { rows, cvBest, trueBest } = useMemo(() => validationCurve(settled), [settled])
  const at = Math.round((state.logLambda - LOG_MIN) / 0.25)
  const here = rows[Math.max(0, Math.min(rows.length - 1, at))]

  const fit = useMemo(
    () =>
      toFlat(
        ridgeSpline(10 ** state.logLambda)
          .fit(data.train.data)
          .predict(GRID_ROWS),
      ).map((v) => Math.max(-3, Math.min(3, v))),
    [data, state.logLambda],
  )

  const opacity = stale ? 0.4 : 1
  const buildCurve = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          band([
            {
              name: '± 1 standard error',
              x: LOG_LAMBDAS,
              lower: rows.map((r) => clip(r.validation - r.se)),
              upper: rows.map((r) => clip(r.validation + r.se)),
              colour: t.tab0,
              opacity: 0.2 * opacity,
            },
          ]),
          lines([
            { name: 'training error', x: LOG_LAMBDAS, y: rows.map((r) => clip(r.training)), colour: t.tab1, opacity },
            {
              name: 'validation error',
              x: LOG_LAMBDAS,
              y: rows.map((r) => clip(r.validation)),
              colour: t.tab0,
              markers: true,
              opacity,
            },
            {
              name: 'true test error',
              x: LOG_LAMBDAS,
              y: rows.map((r) => clip(r.truth)),
              colour: t.fg,
              dash: 'dashed',
              opacity,
            },
          ]),
        ],
        {
          figure: fig,
          title: `n = ${settled.train.x.length}`,
          x: { label: 'log₁₀ λ (more regularised →)', limits: [LOG_MIN, LOG_MAX] },
          y: { label: 'mean squared error', scale: 'log', limits: [LOW, HIGH] },
        },
      ),
    [rows, settled, t, opacity],
  )
  const buildFit = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([{ name: 'training points', x: data.train.x, y: data.train.y, colour: t.muted }]),
          lines([
            { name: 'true curve', x: GRID, y: TRUTH, colour: t.fg, dash: 'dashed' },
            { name: 'ridge fit', x: GRID, y: fit, colour: t.tab2 },
          ]),
        ],
        {
          figure: fig,
          title: `$\\log_{10} \\lambda$ = ${state.logLambda.toFixed(2)}`,
          x: { label: 'x', limits: [-1, 1] },
          y: { label: 'y', limits: [-2.5, 2.5] },
        },
      ),
    [data, fit, state.logLambda, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Validation curve of a ridge penalty"
      controls={
        <>
          <NumberField
            label="log₁₀ λ"
            value={state.logLambda}
            onChange={(x) => set({ logLambda: x })}
            min={LOG_MIN}
            max={LOG_MAX}
            step={0.25}
            format={(v) => v.toFixed(2)}
          />
          <NumberField
            label="training points n"
            value={state.n}
            onChange={(x) => set({ n: x })}
            min={20}
            max={400}
            integer
            ladder={[30, 60, 200]}
          />
          <NumberField
            label="noise σ"
            value={state.noise}
            onChange={(x) => set({ noise: x })}
            min={0.05}
            max={1}
            step={0.05}
          />
          <NumberField
            label="seed"
            value={state.seed}
            onChange={(x) => set({ seed: x })}
            min={0}
            integer
            slider={false}
          />
        </>
      }
      readouts={[
        { label: 'training error at λ', value: fmt(here.training) },
        { label: 'validation error at λ', value: fmt(here.validation) },
        { label: 'true error at λ', value: fmt(here.truth) },
        { label: 'log₁₀ λ chosen by CV', value: LOG_LAMBDAS[cvBest].toFixed(2) },
        { label: 'log₁₀ λ best on truth', value: LOG_LAMBDAS[trueBest].toFixed(2) },
      ]}
      caption={`Ridge regression on a cubic B-spline basis with ${KNOTS} knots, fitted to $n$ points with $x$ uniform on $[-1, 1]$ and $y = \\sin(\\pi x) + \\sigma\\varepsilon$. Left: ${FOLDS}-fold cross-validated error on the training folds (orange) and on the held-out folds (blue), with a band of one standard error (fold standard deviation over $\\sqrt{${FOLDS}}$), against $\\log_{10} \\lambda$; the ink dashed line is the true test error of the model fitted to all $n$ points, measured on ${TEST_SIZE} fresh points. Small $\\lambda$ (left) overfits: the training error is low and the validation error high. Large $\\lambda$ (right) underfits: both errors are high and close. Right: the data (grey), the true curve (ink dashed) and the fit (green) at the $\\lambda$ under the vertical line. Drag the vertical line on the left chart. Errors are clipped to $[${LOW}, ${HIGH}]$.`}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          aspect={720 / 280}
          narrowAspect={360 / 280}
          build={buildCurve}
          overlay={
            <DraggableLine
              colour={t.tab3}
              axis="x"
              value={state.logLambda}
              onChange={(x) => set({ logLambda: Math.max(LOG_MIN, Math.min(LOG_MAX, Math.round(x * 4) / 4)) })}
              min={LOG_MIN}
              max={LOG_MAX}
              step={0.25}
              label="λ"
            />
          }
        />
        <ResponsiveChart className="min-w-0" aspect={720 / 280} narrowAspect={360 / 280} build={buildFit} />
      </div>
    </FigureFrame>
  )
}
