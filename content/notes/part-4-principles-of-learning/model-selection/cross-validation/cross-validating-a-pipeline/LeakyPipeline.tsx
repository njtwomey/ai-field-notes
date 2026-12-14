import { useCallback, useMemo } from 'react'
import { cartesian, lines, points, referenceLines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, useSettled, Select } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { defineEstimator, pipeline, requireVerb, type Estimator } from 'omai-engine/learn'
import { crossValidate, kFold } from 'omai-engine/learn/model-selection'
import { oneHotEncoder, targetEncoder } from 'omai-engine/learn/preprocessing'
import { linearModel } from 'omai-engine/linear'
import { meanSquaredError } from 'omai-engine/metrics'
import { Generator, keyFromPath } from 'omai-engine/random'
import { fromStorage, type TensorLike } from 'omai-engine/tensor'

const N = 100
const TEST = 20000
const STEPS = ['target encoding', 'one-hot encoding'] as const
type Step = (typeof STEPS)[number]
const STEP_OPTIONS = STEPS.map((s) => ({ value: s, label: s }))

const meanEncoder = () => targetEncoder({ smooth: 0, targetType: 'continuous' })

/**
 * Target encoding that encodes its own training rows with the in-sample category means, as the note's pipeline does.
 * omai's `targetEncoder` cross-fits the training rows inside a pipeline (its `fitTransform`), which is the note's
 * "better pipeline"; this estimator has no `fitTransform`, so a pipeline encodes the training rows by `transform`.
 */
const inSampleTargetEncoder = defineEstimator(
  {
    name: 'in-sample-target-encoder',
    kind: 'transformer',
    fit: (data, _h, options) => meanEncoder().fit(data, options).params,
    methods: (params) => {
      const transform = requireVerb(meanEncoder().revive(params), 'transform', 'inSampleTargetEncoder')
      return { transform: (x: TensorLike) => transform(x), nFeaturesIn: 1 }
    },
  },
  {},
)

const encoder = (step: Step): Estimator =>
  step === 'target encoding' ? inSampleTargetEncoder : oneHotEncoder({ handleUnknown: 'ignore' })
/** Least squares with an intercept. */
const leastSquares = () => linearModel({ family: 'gaussian', alpha: 0 })

type Inputs = { step: Step; categories: number; replicates: number }

/** The CV estimates with the encoder outside and inside the folds, and the true error, per replicate. */
function study({ step, categories, replicates }: Inputs) {
  const codes = (rows: number) =>
    fromStorage(
      Float64Array.from({ length: rows }, (_, i) => i % categories),
      [rows, 1],
      'float64',
    )
  const x = codes(N)
  const testX = codes(TEST)
  return Array.from({ length: replicates }, (_, r) => {
    const draw = (part: string, rows: number) => new Generator(keyFromPath(0, 'leaky-pipeline', r, part)).normal([rows])
    const y = draw('y', N)
    const testY = draw('test', TEST)
    // The same key for both cross-validations, so they use the same folds.
    const options = {
      cv: kFold(10, { shuffle: true }),
      scoring: 'neg_mean_squared_error' as const,
      key: keyFromPath(0, 'leaky-pipeline', r, 'cv'),
    }
    // Outside: the encoder is fitted once on all rows; only the regression is cross-validated.
    const encoded = requireVerb(encoder(step).fit({ x, y }), 'transform', 'LeakyPipeline')(x)
    const outside = crossValidate(leastSquares(), { x: encoded, y }, options)
    // Inside: the encoder is a step of the pipeline, refitted on each training fold.
    const whole = pipeline([
      ['encoder', encoder(step)],
      ['regression', leastSquares()],
    ])
    const inside = crossValidate(whole, { x, y }, options)
    const predict = requireVerb(whole.fit({ x, y }), 'predict', 'LeakyPipeline')
    return {
      outside: -outside.mean.neg_mean_squared_error,
      inside: -inside.mean.neg_mean_squared_error,
      truth: meanSquaredError(testY, predict(testX)).estimate.value,
    }
  })
}

/** A categorical input whose categories carry no information about y, encoded outside or inside the folds. */
export function LeakyPipeline() {
  const t = useTokens()
  const { values, set } = useParams({ step: 'target encoding' as Step, perCategory: 5, replicates: 30 })
  const { step, perCategory, replicates } = values
  const categories = Math.max(1, Math.floor(N / perCategory))
  const latest = useMemo<Inputs>(() => ({ step, categories, replicates }), [step, categories, replicates])
  const settled = useSettled(latest)
  const stale = settled !== latest
  const rows = useMemo(() => study(settled), [settled])
  const view = useMemo(() => {
    const avg = (k: 'outside' | 'inside' | 'truth') => rows.reduce((a, r) => a + r[k], 0) / rows.length
    const all = rows.flatMap((r) => [r.outside, r.inside, r.truth, 1])
    const lo = Math.min(...all)
    const hi = Math.max(...all)
    const pad = Math.max(0.01, 0.08 * (hi - lo))
    return {
      diag: [lo, hi],
      // One range for both axes, so with an equal aspect the box shrinks to a square instead of widening x below zero.
      range: [Math.max(0, lo - pad), hi + pad] as [number, number],
      truth: rows.map((r) => r.truth),
      outside: rows.map((r) => r.outside),
      inside: rows.map((r) => r.inside),
      mean: { outside: avg('outside'), inside: avg('inside'), truth: avg('truth') },
    }
  }, [rows])
  const opacity = stale ? 0.4 : 1
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'estimate = truth', x: view.diag, y: view.diag, colour: t.muted, dash: 'dashed', width: 1 }]),
          referenceLines({ y: [{ value: 1, label: 'noise variance' }] }, { colour: t.fg, dash: 'dashed' }),
          points([{ name: 'encoder outside folds', x: view.truth, y: view.outside, colour: t.tab0, opacity }]),
          points([{ name: 'encoder inside folds', x: view.truth, y: view.inside, colour: t.tab1, opacity }]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          adjustable: 'box',
          x: { label: 'true error of the fitted pipeline', limits: view.range },
          y: { label: '10-fold CV estimate', limits: view.range },
        },
      ),
    [view, t, opacity],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A preprocessing step fitted outside the folds"
      controls={
        <>
          <Select label="preprocessing step" value={step} options={STEP_OPTIONS} onChange={(s) => set({ step: s })} />
          <NumberField
            label="rows per category"
            value={perCategory}
            onChange={(x) => set({ perCategory: x })}
            min={2}
            max={25}
            integer
            ladder={[2, 5, 10, 20]}
          />
          <NumberField
            label="replicate data sets"
            value={replicates}
            onChange={(x) => set({ replicates: x })}
            min={5}
            max={100}
            integer
            ladder={[10, 30, 60]}
          />
        </>
      }
      readouts={[
        { label: 'encoder outside folds (mean over replicates)', value: formatNumber(view.mean.outside) },
        { label: 'encoder inside folds (mean over replicates)', value: formatNumber(view.mean.inside) },
        { label: 'true error (mean over replicates)', value: formatNumber(view.mean.truth) },
      ]}
      caption={`${N} rows, one categorical input with ${categories} categories of ${perCategory} rows each, and a target of pure noise with variance 1, so no model can beat a mean squared error of 1 (the ink dashed horizontal line). The input is encoded and then fed to least squares. Each replicate data set gives two points: the 10-fold cross-validation estimate with the encoder fitted once on all rows (outside the folds, blue) and with the encoder refitted inside each training fold (orange), both against the true error of the pipeline fitted to all rows, measured on ${TEST} fresh rows; the grey dashed diagonal marks an exact estimate. Target encoding fitted outside the folds reports errors below 1, which is impossible. One-hot encoding learns only the list of categories and gives the same estimate either way.`}
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.3} build={build} />
    </FigureFrame>
  )
}
