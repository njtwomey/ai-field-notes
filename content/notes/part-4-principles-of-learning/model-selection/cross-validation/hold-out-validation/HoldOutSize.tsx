import { useCallback, useMemo } from 'react'
import { band, cartesian, lines, referenceLines } from 'omai-render/charts'
import { niceRange, type Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  useHeldRange,
  useSettled,
} from 'omai-render/react'
import { crossValidate, shuffleSplit } from 'omai-engine/learn/model-selection'
import { rootMeanSquaredError } from 'omai-engine/metrics'
import { keyFromPath } from 'omai-engine/random'
import { mean, std } from 'omai-engine/stats'
import { fmt } from '../_shared/figure'
import { freshSineSample, ridgePolynomial, sineSample, testMse } from '../_shared/problems'

const FRACTIONS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
const avg = (v: number[]) => mean(v)

type Inputs = { n: number; degree: number; noise: number; replicates: number }

/** The hold-out study: for each dataset and validation fraction, the estimate and the true errors. */
function study({ n, degree, noise, replicates }: Inputs) {
  const learner = ridgePolynomial(degree)
  const fresh = freshSineSample(['hold-out/fresh'], noise, 1000)
  const full: number[] = []
  const est = FRACTIONS.map(() => [] as number[])
  const part = FRACTIONS.map(() => [] as number[])
  for (let r = 0; r < replicates; r++) {
    const { data } = sineSample(['hold-out', r, 'data'], n, noise)
    full.push(testMse(learner.fit(data), fresh))
    FRACTIONS.forEach((f, j) => {
      const cv = crossValidate(learner, data, {
        cv: shuffleSplit(1, { testSize: f }),
        scoring: 'neg_mean_squared_error',
        returnEstimator: true,
        key: keyFromPath(0, 'hold-out', r, 'split', j),
      })
      est[j].push(-cv.mean.neg_mean_squared_error)
      const model = cv.estimators?.[0]
      part[j].push(model ? testMse(model, fresh) : NaN)
    })
  }
  const fullMean = avg(full)
  return {
    fullMean,
    mean: est.map(avg),
    sd: est.map((e) => std(e, { ddof: 1 })),
    part: part.map(avg),
    rmse: est.map((e) => rootMeanSquaredError(full, e).estimate.value),
  }
}

/** The top of a [0, top] axis over these values, rounded up to a nice number. */
const topOf = (values: readonly number[]) => niceRange([0, Math.max(1e-9, ...values.filter(Number.isFinite)) * 1.04])[1]

/**
 * Hold-out validation of a polynomial fit, repeated over many datasets: the estimate's mean and spread against the
 * validation fraction, beside the true error of the model it scores and of the model refitted on all the data.
 */
export function HoldOutSize() {
  const t = useTokens()
  const { values, set } = useParams({ n: 60, degree: 5, noise: 0.3, replicates: 200, fraction: 0.3 })
  const { n, degree, noise, replicates } = values
  const latest = useMemo<Inputs>(() => ({ n, degree, noise, replicates }), [n, degree, noise, replicates])
  const settled = useSettled(latest)
  const stale = settled !== latest
  const v = useMemo(() => study(settled), [settled])
  const j = Math.min(FRACTIONS.length - 1, Math.max(0, Math.round(values.fraction * 10) - 1))
  const nVal = Math.ceil(FRACTIONS[j] * n)
  const errorTop = useHeldRange(
    [0, topOf([...v.mean.map((m, i) => m + v.sd[i]), ...v.part, v.fullMean])],
    `${settled.n}/${settled.degree}/${settled.noise}`,
  )[1]
  const opacity = stale ? 0.4 : 1
  const buildErrors = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          band([
            {
              name: '±1 sd over datasets',
              x: FRACTIONS,
              lower: v.mean.map((m, i) => m - v.sd[i]),
              upper: v.mean.map((m, i) => m + v.sd[i]),
              colour: t.tab0,
              opacity: 0.2 * opacity,
            },
          ]),
          lines([
            { name: 'hold-out estimate (mean)', x: FRACTIONS, y: v.mean, colour: t.tab0, markers: true, opacity },
            { name: 'true error of the model scored', x: FRACTIONS, y: v.part, colour: t.tab1, markers: true, opacity },
            {
              name: 'true error of the model on all n',
              x: [0.05, 0.95],
              y: [v.fullMean, v.fullMean],
              colour: t.fg,
              dash: 'dashed',
            },
          ]),
        ],
        {
          figure: fig,
          title: 'estimate and truth',
          // The caption gives the key: four legend rows under the title took a third of the plot's height.
          legend: false,
          x: { label: 'fraction of the data held out', limits: [0.05, 0.95] },
          y: { label: 'mean squared error', limits: [0, errorTop] },
        },
      ),
    [v, t, opacity, errorTop],
  )
  const buildTotal = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'RMS error', x: FRACTIONS, y: v.rmse, colour: t.tab2, markers: true, opacity }]),
          referenceLines({ x: [{ value: FRACTIONS[j] }] }, { colour: t.muted, dash: 'dashed' }),
        ],
        {
          figure: fig,
          title: 'total error of the estimate',
          x: { label: 'fraction of the data held out', limits: [0.05, 0.95] },
          y: { label: 'RMS error about the final model’s error', limits: [0, topOf(v.rmse)] },
        },
      ),
    [v, t, opacity, j],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="How much data to hold out"
      controls={
        <>
          <NumberField
            label="data points n"
            value={n}
            onChange={(x) => set({ n: x })}
            min={20}
            max={400}
            integer
            ladder={[30, 60, 120, 240]}
          />
          <NumberField
            label="polynomial degree"
            value={degree}
            onChange={(x) => set({ degree: x })}
            min={1}
            max={9}
            integer
            ladder={[1, 3, 5, 7]}
          />
          <NumberField
            label="noise σ"
            value={noise}
            onChange={(x) => set({ noise: x })}
            min={0.05}
            max={1}
            step={0.05}
          />
          <NumberField
            label="datasets drawn"
            value={replicates}
            onChange={(x) => set({ replicates: x })}
            min={20}
            max={1000}
            integer
            ladder={[100, 200, 500]}
          />
          <NumberField
            label="validation fraction"
            value={values.fraction}
            onChange={(x) => set({ fraction: x })}
            min={0.1}
            max={0.9}
            step={0.1}
          />
        </>
      }
      readouts={[
        { label: 'training / validation points', value: `${n - nVal} / ${nVal}` },
        { label: 'hold-out estimate (mean ± sd)', value: `${fmt(v.mean[j])} ± ${fmt(v.sd[j])}` },
        { label: 'true error, model scored', value: fmt(v.part[j]) },
        { label: 'true error, model on all n', value: fmt(v.fullMean) },
        { label: 'RMS error about the final model’s error', value: fmt(v.rmse[j]) },
      ]}
      caption={`A polynomial with a small ridge penalty (0.1, which keeps fits to a few points stable) is fitted to $n$ points of $y = \\sin(\\pi x) + \\sigma\\varepsilon$, $x$ uniform on $[-1, 1]$, and scored on a held-out fraction of them. The experiment is repeated on ${replicates} independent datasets. Left: the mean hold-out estimate (blue, with a band of ±1 standard deviation over datasets), the true error of the model it scores (orange), fitted on the remaining points, and the true error of the model refitted on all $n$ points (ink dashed), each true error measured on 1,000 fresh points. The estimate's mean lies on the error of the model it scores: it is unbiased for that model. That model is fitted on fewer points than the final one, so the estimate is pessimistic, more so as the held-out fraction grows; its spread grows as the fraction shrinks. Right: the root-mean-square difference (green) between the estimate and the final model's true error, which combines the two. Drag the vertical line to read the numbers at one fraction; raise the degree to steepen the learning curve.`}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          aspect={720 / 280}
          narrowAspect={360 / 280}
          build={buildErrors}
          overlay={
            <DraggableLine
              colour={t.tab3}
              axis="x"
              value={FRACTIONS[j]}
              onChange={(x) => set({ fraction: Math.min(0.9, Math.max(0.1, Math.round(x * 10) / 10)) })}
              min={0.1}
              max={0.9}
              step={0.1}
              label="held out"
            />
          }
        />
        <ResponsiveChart className="min-w-0" aspect={720 / 280} narrowAspect={360 / 280} build={buildTotal} />
      </div>
    </FigureFrame>
  )
}
