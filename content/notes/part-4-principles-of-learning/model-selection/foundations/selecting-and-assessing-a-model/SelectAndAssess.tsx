import { useCallback, useMemo } from 'react'
import { cartesian, lines, points, referenceLines, segments } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  useParams,
  usePlayback,
  useTokens,
  useSettled,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { gridSearchCV, kFold, nestedCrossValidation, oneStandardErrorRule } from 'omai-engine/learn/model-selection'
import { meanSquaredError } from 'omai-engine/metrics'
import { keyFromPath } from 'omai-engine/random'
import { fromStorage, item, mean, square, std, sub, toFlat } from 'omai-engine/tensor'
import {
  freshSineSample,
  psplineEstimator,
  psplineFit,
  sineSample,
  type SineSample,
} from '../../cross-validation/_shared/problems'

/** Rows drawn: the first 75 are the development set, the last 25 the test set. */
const ROWS = 100
const DEV = 75
const TEST = ROWS - DEV
const NOISE = 0.3
const FOLDS = 10
const FRESH = 5000
/** 25 penalties, log-spaced from 10⁻⁴ to 10⁴. */
const LAMBDAS = Array.from({ length: 25 }, (_, i) => Number((10 ** (-4 + (i * 8) / 24)).toPrecision(3)))
const PENALTIES = { lambda: LAMBDAS }
const SCORE = 'neg_mean_squared_error'
const ENDS = [LAMBDAS[0], LAMBDAS[LAMBDAS.length - 1]]
const STEPS = [
  'validation curve',
  '10-fold cross-validation',
  'one standard error',
  'optimism of the minimum',
  'nested cross-validation',
  'test set',
]
/** Short tick names: under a half-width chart longer ones were hidden as overlapping. */
const ESTIMATES = ['training', 'best CV', 'nested CV', 'test set']

const fmt = (v: number) => (Number.isFinite(v) ? formatNumber(Number(v.toPrecision(3))) : '—')
const mse = (y: Float64Array, predicted: Float64Array) => meanSquaredError(y, predicted).estimate.value

/** The whole procedure on one data set: the curves of steps 1–4, the nested estimate and the test-set estimate. */
function study(seed: number, fresh: SineSample) {
  const path = ['selecting-and-assessing', seed] as const
  const all = sineSample([...path, 'data'], ROWS, NOISE)
  const devX = all.x.slice(0, DEV)
  const devY = all.y.slice(0, DEV)
  const testX = all.x.slice(DEV)
  const testY = all.y.slice(DEV)
  const dev = { x: fromStorage(devX, [DEV, 1], 'float64'), y: fromStorage(devY, [DEV], 'float64') }
  const learner = psplineEstimator(LAMBDAS[0])
  // The search on all 75 development rows: the 10-fold curve of steps 2–4.
  const cv = gridSearchCV(learner, PENALTIES, dev, {
    cv: kFold(FOLDS, { shuffle: true }),
    scoring: SCORE,
    refit: false,
    key: keyFromPath(0, ...path, 'cv', 'unnested'),
  })
  const foldErrors = (cv.splitTestScores[SCORE] ?? []).map((f) => f.map((v) => -v))
  const cvMean = foldErrors.map((f) => item(mean(f)))
  // Each candidate's standard error: the sample standard deviation over folds over √K.
  const se = foldErrors.map((f) => item(std(f, undefined, { ddof: 1 })) / Math.sqrt(FOLDS))
  const best = cv.bestIndex
  const chosen = oneStandardErrorRule(
    cvMean.map((v) => -v),
    se,
    { complexity: LAMBDAS.map((l) => -l) },
  )
  const nest = nestedCrossValidation(learner, PENALTIES, dev, {
    outerCv: kFold(FOLDS, { shuffle: true }),
    innerCv: kFold(FOLDS, { shuffle: true }),
    scoring: SCORE,
    key: keyFromPath(0, ...path, 'cv', 'nested'),
  })
  const fits = LAMBDAS.map((lambda) => psplineFit(devX, devY, lambda))
  const final = fits[best].predict(testX)
  const squared = toFlat(square(sub(testY, final)))
  return {
    train: fits.map((m) => mse(devY, m.predict(devX))),
    truth: fits.map((m) => mse(fresh.y, m.predict(fresh.x))),
    edf: fits.map((m) => m.edf),
    cv: cvMean,
    se,
    best,
    chosen,
    threshold: cvMean[best] + se[best],
    nestedScore: -nest.mean,
    nestedSe: item(std(nest.scores, undefined, { ddof: 1 })) / Math.sqrt(FOLDS),
    perFold: nest.chosen.map((c) => Number(c.lambda)),
    test: mse(testY, final),
    testSe: item(std(Float64Array.from(squared), undefined, { ddof: 1 })) / Math.sqrt(TEST),
  }
}

/**
 * One regression problem taken through selection and assessment: a validation curve, 10-fold cross-validation with
 * standard errors, the one-standard-error choice, the optimism of the best score against the true error, nested
 * cross-validation and a held-out test set. Every number comes from engine calls; a Player walks the six steps.
 */
/** Frames each step is shown for while playing. */
const HOLD = 60

export function SelectAndAssess() {
  const t = useTokens()
  const { values, set } = useParams({ seed: 56 })
  const { seed } = values
  /** Each of the six steps holds for a second at 60 fps, so playing reads as a slide show, not a flash. */
  const playback = usePlayback((STEPS.length - 1) * HOLD + 1, { fps: 60 })
  const step = Math.min(STEPS.length - 1, Math.floor(playback.frame / HOLD))
  const fresh = useMemo(() => freshSineSample(['selecting-and-assessing'], NOISE, FRESH), [])
  const settled = useSettled(seed)
  const stale = settled !== seed
  const r = useMemo(() => study(settled, fresh), [settled, fresh])
  const view = useMemo(() => {
    const bars = LAMBDAS.map((l, i) => ({ from: [l, r.cv[i] - r.se[i]] as const, to: [l, r.cv[i] + r.se[i]] as const }))
    // The error axis holds every curve of every step (the CV error at large λ ran past a fixed 0.35).
    const all = [...r.train, ...r.truth, ...r.cv.map((v, i) => v + r.se[i]), ...r.cv.map((v, i) => v - r.se[i])]
    const errRange: [number, number] = [Math.min(...all.filter((v) => v > 0)) / 1.15, Math.max(...all) * 1.15]
    return { bars, lambdaCv: LAMBDAS[r.best], lambda1se: LAMBDAS[r.chosen], errFinal: r.truth[r.best], errRange }
  }, [r])
  const opacity = stale ? 0.4 : 1
  const buildCurves = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          ...(step >= 1 ? [segments(view.bars, { name: '±1 SE', colour: t.tab0, opacity })] : []),
          lines([
            { name: 'training error', x: LAMBDAS, y: r.train, colour: t.tab1, opacity },
            { name: `${FOLDS}-fold CV`, x: LAMBDAS, y: r.cv, colour: t.tab0, markers: true, opacity },
            ...(step >= 2
              ? [
                  {
                    name: 'min + 1 SE',
                    x: ENDS,
                    y: [r.threshold, r.threshold],
                    colour: t.tab0,
                    dash: 'dashed' as const,
                  },
                ]
              : []),
            ...(step >= 3
              ? [{ name: 'true error', x: LAMBDAS, y: r.truth, colour: t.fg, dash: 'dashed' as const, opacity }]
              : []),
          ]),
          ...(step >= 1
            ? [referenceLines({ x: [{ value: view.lambdaCv, label: 'CV min' }] }, { colour: t.tab0, dash: 'dashed' })]
            : []),
          ...(step >= 2
            ? [
                points([
                  {
                    x: [view.lambda1se],
                    y: [r.cv[r.chosen]],
                    labels: ['1-SE choice'],
                    labelPosition: 'top',
                    colour: t.fg,
                    size: 8,
                  },
                ]),
              ]
            : []),
        ],
        {
          figure: fig,
          title: STEPS[step],
          x: { label: 'penalty λ (more regularised →)', scale: 'log' },
          y: { label: 'mean squared error', scale: 'log', limits: view.errRange },
        },
      ),
    [r, view, step, t, opacity],
  )
  const buildFinal = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          ...(step >= 3
            ? [
                lines([
                  {
                    name: 'true error',
                    x: [-0.5, ESTIMATES.length - 0.5],
                    y: [view.errFinal, view.errFinal],
                    colour: t.fg,
                    dash: 'dashed',
                  },
                ]),
              ]
            : []),
          ...(step >= 1
            ? [
                points([{ name: 'training error', x: [0], y: [r.train[r.best]], colour: t.tab1, opacity }]),
                points([{ name: 'best CV score', x: [1], y: [r.cv[r.best]], colour: t.tab0, opacity }]),
              ]
            : []),
          ...(step >= 4
            ? [
                lines([
                  {
                    name: 'nested ± 1 SE',
                    x: [2, 2],
                    y: [r.nestedScore - r.nestedSe, r.nestedScore + r.nestedSe],
                    colour: t.tab2,
                  },
                ]),
                points([{ name: 'nested CV', x: [2], y: [r.nestedScore], colour: t.tab2, opacity }]),
              ]
            : []),
          ...(step >= 5
            ? [
                lines([{ name: 'test ± 1 SE', x: [3, 3], y: [r.test - r.testSe, r.test + r.testSe], colour: t.tab2 }]),
                points([{ name: 'test set', x: [3], y: [r.test], colour: t.tab2, opacity }]),
              ]
            : []),
        ],
        {
          figure: fig,
          title: 'the final model',
          x: {
            label: 'estimate of the final model’s error',
            limits: [-0.5, ESTIMATES.length - 0.5],
            ticks: { interval: 1 },
            format: (x) => (Number.isInteger(x) ? (ESTIMATES[x] ?? '') : ''),
          },
          y: { label: 'mean squared error', limits: [0.04, 0.16] },
        },
      ),
    [r, view, step, t, opacity],
  )
  const readouts = [
    ...(step === 0
      ? [
          { label: 'training error at λ = 10⁻⁴', value: `${fmt(r.train[0])}, df ${fmt(r.edf[0])}` },
          {
            label: 'training error at λ = 10⁴',
            value: `${fmt(r.train[LAMBDAS.length - 1])}, df ${fmt(r.edf[LAMBDAS.length - 1])}`,
          },
        ]
      : []),
    ...(step >= 1
      ? [
          {
            label: 'CV minimum',
            value: `λ = ${fmt(view.lambdaCv)}: ${fmt(r.cv[r.best])} ± ${fmt(r.se[r.best])}, df ${fmt(r.edf[r.best])}`,
          },
        ]
      : []),
    ...(step >= 2
      ? [
          {
            label: 'one-standard-error choice',
            value: `λ = ${fmt(view.lambda1se)}: ${fmt(r.cv[r.chosen])} ≤ ${fmt(r.threshold)}, df ${fmt(r.edf[r.chosen])}`,
          },
        ]
      : []),
    ...(step >= 3
      ? [
          { label: 'true error at the CV minimum', value: fmt(view.errFinal) },
          { label: 'true error at the 1-SE choice', value: fmt(r.truth[r.chosen]) },
          { label: 'best CV score minus true error', value: fmt(r.cv[r.best] - view.errFinal) },
        ]
      : []),
    ...(step >= 4
      ? [
          { label: 'nested estimate', value: `${fmt(r.nestedScore)} ± ${fmt(r.nestedSe)}` },
          { label: 'λ chosen in each outer fold', value: r.perFold.map((v) => fmt(v)).join(', ') },
        ]
      : []),
    ...(step >= 5 ? [{ label: 'test error (25 rows)', value: `${fmt(r.test)} ± ${fmt(r.testSe)}` }] : []),
  ]
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Selecting and assessing a P-spline penalty"
      playback={playback}
      controls={
        <>
          <NumberField
            label="data set (seed)"
            value={seed}
            onChange={(x) => set({ seed: x })}
            min={1}
            max={999}
            integer
            ladder={[56, 1, 2, 3]}
          />
          <div className="w-full">
            <Player
              controller={playback}
              stamp={(k) => `step ${Math.min(STEPS.length - 1, Math.floor(k / HOLD)) + 1} of ${STEPS.length}`}
            />
          </div>
        </>
      }
      readouts={readouts}
      caption={`${ROWS} points of $y = \\sin(\\pi x) + ${NOISE}\\varepsilon$ with $x$ uniform on $[-1, 1]$; the first ${DEV} are the development set and the last ${TEST} the test set. The learner is a P-spline (cubic B-splines on 15 intervals, second-difference penalty $\\lambda$) at 25 penalties from $10^{-4}$ to $10^4$. Step through with the player. Left: the training error (orange) and the ${FOLDS}-fold cross-validation error (blue) on the development set (step 1), ±1 standard error bars and the blue dashed line at the cross-validation minimum (step 2), the one-standard-error threshold and the choice it gives (step 3), and the true error of each fit, measured on ${FRESH} fresh points (ink dashed, step 4). Right: estimates of the error of the final model, the fit at the cross-validation minimum refitted on all ${DEV} development rows, beside its true error (ink dashed, step 4): its training error (orange) and the best cross-validation score (blue) (step 2), nested 10 × 10-fold cross-validation (step 5) and the ${TEST}-row test set (step 6), both green, with ±1 standard error. Change the seed to draw another data set and watch the estimates scatter about the truth.`}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={720 / 280} narrowAspect={360 / 280} build={buildCurves} />
        <ResponsiveChart className="min-w-0" aspect={720 / 280} narrowAspect={360 / 280} build={buildFinal} />
      </div>
    </FigureFrame>
  )
}
