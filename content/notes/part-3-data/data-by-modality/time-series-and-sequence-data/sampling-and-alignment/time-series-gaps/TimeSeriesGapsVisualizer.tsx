import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'

type VisualizerMode = 'imputation_strategies' | 'grud_decay' | 'lookahead_leakage'

const VISUALIZER_MODES: { value: VisualizerMode; label: string }[] = [
  { value: 'imputation_strategies', label: 'Imputation Profiles: Forward Fill vs Bounded Staleness' },
  { value: 'grud_decay', label: 'GRU-D Temporal Decay: Elapsed Time Delta vs Mean Reversion (Che 2018)' },
  { value: 'lookahead_leakage', label: 'Look-Ahead Bias: Bidirectional Spline vs Causal Evaluation Gap' },
]

export function TimeSeriesGapsVisualizer() {
  const { values, set } = useParams({
    visualizerMode: 'imputation_strategies' as VisualizerMode,
    gapDuration: 5,
    stalenessThreshold: 3,
  })

  const { visualizerMode, gapDuration, stalenessThreshold } = values

  const results = useMemo(() => {
    if (visualizerMode === 'imputation_strategies') {
      // Time axis from t = 0 to 14
      const timeSteps = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
      // Gap starts at t = 3, lasts gapDuration steps
      // Pre-gap value at t=3 is 70, post-gap value at t=3+gapDuration is 40
      const gapStart = 3
      const gapEnd = Math.min(13, gapStart + gapDuration)

      // Forward Fill (LOCF): stays at 70 throughout the gap
      const locf = timeSteps.map((t) => {
        if (t <= gapStart) return 70 - t * 2
        if (t < gapEnd) return 70 - gapStart * 2
        return 40 - (t - gapEnd) * 1.5
      })

      // Bounded staleness: after stalenessThreshold steps into gap, decays to global mean (50)
      const bounded = timeSteps.map((t) => {
        if (t <= gapStart) return 70 - t * 2
        const elapsed = t - gapStart
        if (t < gapEnd) {
          if (elapsed <= stalenessThreshold) return 70 - gapStart * 2
          return 50 // reverted to empirical baseline / flagged invalid
        }
        return 40 - (t - gapEnd) * 1.5
      })

      const currElapsed = gapDuration
      const isStale = currElapsed > stalenessThreshold

      return {
        x: timeSteps,
        y: bounded,
        baseline: locf,
        stat1: `Gap duration: ${gapDuration} steps (t=${gapStart} to ${gapEnd})`,
        stat2: `Max staleness threshold: ${stalenessThreshold} steps`,
        stat3: isStale ? 'Stale observation expired' : 'Within staleness limit',
        warning: isStale
          ? `Gap exceeds staleness threshold by ${currElapsed - stalenessThreshold} steps: forward-filled values revert to empirical baseline`
          : 'Values forward-filled safely within permitted freshness window',
        axisXLabel: 'Timeline Timestamp (Steps t)',
        axisYLabel: 'Imputed Sensor Signal Value',
        xRange: [-0.5, 14.5] as [number, number],
        yRange: [25, 80] as [number, number],
      }
    } else if (visualizerMode === 'grud_decay') {
      // Elapsed steps delta_t from 0 to 12
      const deltas = [0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12]
      // Decay factor gamma = exp(-0.35 * delta)
      const gamma = deltas.map((d) => Math.exp(-0.35 * d) * 100)
      // Mean reversion weight (1 - gamma)
      const meanReversion = deltas.map((d) => (1 - Math.exp(-0.35 * d)) * 100)

      const currDelta = gapDuration
      const currGamma = Math.exp(-0.35 * currDelta) * 100
      const currReversion = (1 - Math.exp(-0.35 * currDelta)) * 100

      return {
        x: deltas,
        y: gamma,
        baseline: meanReversion,
        stat1: `Elapsed time delta: ${currDelta} steps`,
        stat2: `Last-obs weight gamma: ${currGamma.toFixed(1)}%`,
        stat3: `Global-mean weight: ${currReversion.toFixed(1)}%`,
        warning:
          currGamma < 20
            ? 'Long gap: Imputation memory has faded; GRU-D state relies almost entirely on global empirical mean'
            : 'Short gap: Recent measurement carries dominant weight in continuous hidden state update',
        axisXLabel: 'Elapsed Inactivity Duration (Steps $\\delta_t$)',
        axisYLabel: 'Weight Contribution to State Update (%)',
        xRange: [-0.5, 12.5] as [number, number],
        yRange: [0, 105] as [number, number],
      }
    } else {
      // Look-ahead leakage: Artificial offline test score improvement from acausal interpolation
      const gaps = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
      // Causal forward fill test error (MAE): error grows with gap length
      const causalError = gaps.map((g) => 2.5 + g * 1.8)
      // Acausal bidirectional interpolation error: artificially low because it cheats with future anchor
      const acausalError = gaps.map((g) => 2.5 + g * 0.4)

      const currCausal = 2.5 + gapDuration * 1.8
      const currAcausal = 2.5 + gapDuration * 0.4
      const leakageGap = currCausal - currAcausal

      return {
        x: gaps,
        y: causalError,
        baseline: acausalError,
        stat1: `Gap length: ${gapDuration} steps`,
        stat2: `Causal online MAE: ${currCausal.toFixed(1)}`,
        stat3: `Acausal leaked gap: -${leakageGap.toFixed(1)} MAE (biased)`,

        warning:
          'CRITICAL LEAKAGE: Centred spline or backward fill peeks at post-gap future measurements, creating phantom test accuracy',
        axisXLabel: 'Missing Series Gap Duration (Steps)',
        axisYLabel: 'Forecast Evaluation Error (MAE)',
        xRange: [0.5, 10.5] as [number, number],
        yRange: [0, Math.max(...causalError) * 1.1] as [number, number],
      }
    }
  }, [visualizerMode, gapDuration, stalenessThreshold])

  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name:
                visualizerMode === 'imputation_strategies'
                  ? 'Unbounded LOCF (Indefinite Carry-Forward)'
                  : visualizerMode === 'grud_decay'
                    ? 'Global Empirical Baseline Weight (1 - gamma)'
                    : 'Acausal Bidirectional Interpolation (Look-Ahead Leakage)',
              x: results.x,
              y: results.baseline,
              colour: t.tab2,
              dash: 'dashed',
              width: 1.8,
            },
            {
              name:
                visualizerMode === 'imputation_strategies'
                  ? 'Bounded Staleness Imputation Trajectory'
                  : visualizerMode === 'grud_decay'
                    ? 'Last-Observation Carry Weight gamma'
                    : 'Causal Online Forecast Error (Realistic)',
              x: results.x,
              y: results.y,
              colour: t.tab0,
              width: 2.5,
            },
          ]),
          points([{ name: 'Discrete Observations', x: results.x, y: results.y, colour: t.tab0, size: 7 }]),
        ],
        {
          figure: fig,
          title: 'Gap Imputation Profile',
          x: { label: results.axisXLabel, limits: results.xRange },
          y: { label: results.axisYLabel, limits: results.yRange },
        },
      ),
    [results, visualizerMode, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Gaps in Time Series: Imputation Dynamics, Temporal Decay, and Look-Ahead Leakage"
      caption={
        'Evaluating missingness in temporal series: Forward fill bounded by maximum staleness, continuous decay toward population baselines in GRU-D, and the catastrophic validation gap induced by acausal interpolation.'
      }
      controls={
        <>
          <Select
            label="gap processing paradigm"
            value={visualizerMode}
            options={VISUALIZER_MODES}
            onChange={(v) => set({ visualizerMode: v })}
          />
          <NumberField
            label="missing gap length $\delta_t$"
            value={gapDuration}
            onChange={(v) => set({ gapDuration: v })}
            min={2}
            max={10}
            step={1}
            integer
          />
          <NumberField
            label="max allowed staleness $\tau_{\max}$"
            value={stalenessThreshold}
            onChange={(v) => set({ stalenessThreshold: v })}
            min={1}
            max={8}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'Temporal Span', value: results.stat1 },
        { label: 'Freshness Policy', value: results.stat2 },
        {
          label: (
            <>
              <span
                aria-hidden
                className="mr-1.5 inline-block size-2 rounded-full"
                style={{ background: visualizerMode === 'lookahead_leakage' ? t.tab7 : t.tab0 }}
              />
              {visualizerMode === 'imputation_strategies'
                ? 'Freshness Status'
                : visualizerMode === 'grud_decay'
                  ? 'Mean Reversion'
                  : 'Evaluation Gap'}
            </>
          ),
          value: results.stat3,
        },
        {
          label: (
            <>
              <span aria-hidden className="mr-1.5 inline-block size-2 rounded-full" style={{ background: t.tab3 }} />
              Pipeline Directive
            </>
          ),
          value: results.warning,
        },
      ]}
    >
      <ResponsiveChart aspect={2} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
