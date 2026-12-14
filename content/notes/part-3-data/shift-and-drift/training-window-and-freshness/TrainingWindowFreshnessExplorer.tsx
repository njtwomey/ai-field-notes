import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'
import { Generator } from 'omai-engine/random'
import { item } from 'omai-engine/tensor'

type WeightingScheme = 'rectangular' | 'exponential'

const WEIGHTING_SCHEME_OPTIONS: { value: WeightingScheme; label: string }[] = [
  { value: 'rectangular', label: 'Uniform sliding window (hard cutoff)' },
  { value: 'exponential', label: 'Exponential recency weighting ($\\gamma = 0.94$)' },
]

type RegimeBreak = 'none' | 'structural_break'

const REGIME_BREAK_OPTIONS: { value: RegimeBreak; label: string }[] = [
  { value: 'none', label: 'Smooth gradual drift' },
  { value: 'structural_break', label: 'Sudden regime shift at $t = 50$' },
]

export function TrainingWindowFreshnessExplorer() {
  const { values, set } = useParams({
    windowLength: 35,
    weightingScheme: 'rectangular' as WeightingScheme,
    regimeBreak: 'structural_break' as RegimeBreak,
  })

  const results = useMemo(() => {
    const rng = new Generator(61)
    const T_TOTAL = 80
    const timeIndices: number[] = []
    const trueSignal: number[] = []
    const noisyObservations: number[] = []

    for (let t = 0; t <= T_TOTAL; t++) {
      timeIndices.push(t)
      // Base non-stationary dynamic: gradual linear slope
      let sig = 0.03 * t
      if (values.regimeBreak === 'structural_break' && t >= 50) {
        // Sudden downward regime shift at t = 50
        // Sudden downward regime shift at t = 50
        sig -= 1.8
      }
      trueSignal.push(sig)
      noisyObservations.push(sig + item(rng.normal([], 0, 0.45)))
    }

    // Deploy model at current time T = 80 to predict immediate next step T = 81
    const T_NOW = 80
    const W = values.windowLength
    const windowStart = Math.max(0, T_NOW - W)

    // Fit model using selected window
    let weightSum = 0
    let weightedTargetSum = 0
    const windowPointsX: number[] = []
    const windowPointsY: number[] = []

    for (let t = windowStart; t <= T_NOW; t++) {
      let w = 1.0
      if (values.weightingScheme === 'exponential') {
        w = Math.pow(0.94, T_NOW - t)
      }
      weightSum += w
      weightedTargetSum += w * noisyObservations[t]
      windowPointsX.push(t)
      windowPointsY.push(noisyObservations[t])
    }

    const currentPrediction = weightSum > 0 ? weightedTargetSum / weightSum : 0
    const trueFutureVal = trueSignal[T_NOW]

    // Bias = difference between expected prediction and true current state
    // Variance = inversely proportional to effective sample size
    const effSampleSize = values.weightingScheme === 'rectangular' ? W : weightSum * 0.75
    const variance = 0.45 ** 2 / Math.max(1, effSampleSize)
    const bias = Math.abs(currentPrediction - trueFutureVal)
    const mse = bias * bias + variance

    let diagnosis = 'Balanced Freshness'
    if (W < 20) {
      diagnosis = 'High Variance (Window too short / noisy)'
    } else if (
      values.regimeBreak === 'structural_break' &&
      windowStart < 50 &&
      values.weightingScheme === 'rectangular'
    ) {
      diagnosis = 'Severe Stale Bias (Includes pre-break regime)'
    } else if (W > 55 && values.weightingScheme === 'rectangular') {
      diagnosis = 'Stale Bias (Lagging drift)'
    }

    // Prediction horizontal line across window
    const predLineX = [windowStart, T_NOW]
    const predLineY = [currentPrediction, currentPrediction]

    return {
      timeIndices,
      trueSignal,
      noisyObservations,
      windowPointsX,
      windowPointsY,
      predLineX,
      predLineY,
      currentPrediction,
      bias,
      variance,
      mse,
      diagnosis,
    }
  }, [values.windowLength, values.weightingScheme, values.regimeBreak])

  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'underlying non-stationary target dynamic',
              x: results.timeIndices,
              y: results.trueSignal,
              colour: t.tab0,
              width: 2,
            },
          ]),
          points([
            {
              name: 'historical noisy observations',
              x: results.timeIndices,
              y: results.noisyObservations,
              colour: t.tab2,
              size: 3,
            },
          ]),
          points([
            {
              name: 'active training window observations',
              x: results.windowPointsX,
              y: results.windowPointsY,
              colour: t.tab1,
              size: 5,
            },
          ]),
          lines([
            {
              name: 'window-fitted model prediction',
              x: results.predLineX,
              y: results.predLineY,
              colour: t.tab3,
              width: 3,
            },
          ]),
        ],
        {
          figure: fig,
          title: 'Historical telemetry, structural breaks, and windowed estimator',
          x: { label: 'historical time index $t$ (current time $T = 80$)', limits: [0, 80] },
          y: { label: 'time series value / prediction', limits: [-2.5, 3.0] },
        },
      ),
    [results, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Training window length and data freshness: the temporal bias-variance trade-off"
      caption="Evaluating training window length under temporal distribution shifts. A short window ($W < 20$) minimizes stale data bias but suffers high estimation variance from small sample size. A long window ($W > 60$) pools abundant samples but introduces stale historical bias, especially across structural regime shifts. Exponential recency weighting discounts obsolete history, stabilizing predictions across regime breaks."
      controls={
        <>
          <NumberField
            label="training window length (days)"
            value={values.windowLength}
            onChange={(v) => set({ windowLength: v })}
            min={10}
            max={80}
            step={5}
            integer
          />
          <Select
            label="window weighting scheme"
            value={values.weightingScheme}
            options={WEIGHTING_SCHEME_OPTIONS}
            onChange={(v) => set({ weightingScheme: v })}
          />
          <Select
            label="temporal regime dynamic"
            value={values.regimeBreak}
            options={REGIME_BREAK_OPTIONS}
            onChange={(v) => set({ regimeBreak: v })}
          />
        </>
      }
      readouts={[
        { label: 'current model prediction', value: results.currentPrediction.toFixed(2) },
        { label: 'historical bias', value: results.bias.toFixed(3) },
        { label: 'sample variance', value: results.variance.toFixed(3) },
        { label: 'total generalization error (MSE)', value: results.mse.toFixed(3) },
        { label: 'freshness balance', value: results.diagnosis },
      ]}
    >
      <ResponsiveChart aspect={2} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
