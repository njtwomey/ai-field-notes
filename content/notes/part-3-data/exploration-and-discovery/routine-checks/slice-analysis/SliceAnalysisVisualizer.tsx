import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'

type AnalysisModeOption = 'disparity' | 'shrinkage' | 'simpsons'

const ANALYSIS_MODE_OPTIONS: { value: AnalysisModeOption; label: string }[] = [
  { value: 'disparity', label: 'Disaggregated Error Rates (Aggregate vs Subgroups)' },
  { value: 'shrinkage', label: 'Thin Slices & Empirical Bayes Shrinkage' },
  { value: 'simpsons', label: 'Simpson’s Paradox (Aggregate Inversion)' },
]

export function SliceAnalysisVisualizer() {
  const { values, set } = useParams({
    analysisMode: 'disparity' as AnalysisModeOption,
    thinSampleSize: 15,
    intersectionalDifficulty: 2.4,
  })

  const { analysisMode, thinSampleSize, intersectionalDifficulty } = values

  const results = useMemo(() => {
    if (analysisMode === 'disparity') {
      // 4 slices:
      // S1: Majority Tier 1 (N = 8000, error = 4.2%)
      // S2: Majority Tier 2 (N = 5000, error = 6.1%)
      // S3: Thin Enterprise (N = 300, error = 12.0%)
      // S4: Intersectional Minority (N = 200, error = 4.2 * difficulty)
      const slices = [1, 2, 3, 4]
      const s4Error = Math.min(65.0, 4.2 * intersectionalDifficulty * 3.5)
      const errorRates = [4.2, 6.1, 12.0, s4Error]
      // Weighted aggregate: (8000*4.2 + 5000*6.1 + 300*12 + 200*s4Error) / 13500
      const aggError = (8000 * 4.2 + 5000 * 6.1 + 300 * 12 + 200 * s4Error) / 13500
      const aggregateLine = slices.map(() => aggError)

      return {
        x: slices,
        y: errorRates,
        benchmark: aggregateLine,
        aggError,
        s4Error,
        gap: s4Error - aggError,
      }
    } else if (analysisMode === 'shrinkage') {
      // Show shrinkage across sample sizes N from 5 to 100
      const nValues = [5, 10, 15, 25, 40, 60, 80, 100]
      const priorMean = 8.0 // global error 8%
      const rawObserved = 24.0 // raw observed error in slice

      // Shrinkage formula: lambda = N / (N + tau^2)
      // shrunk = lambda * raw + (1 - lambda) * prior
      const tau = 25.0
      const shrunkEstimates = nValues.map((n) => {
        const weight = n / (n + tau)
        return weight * rawObserved + (1 - weight) * priorMean
      })

      const rawLine = nValues.map(() => rawObserved)
      const priorLine = nValues.map(() => priorMean)

      const currentWeight = thinSampleSize / (thinSampleSize + tau)
      const currentShrunk = currentWeight * rawObserved + (1 - currentWeight) * priorMean

      return {
        x: nValues,
        y: shrunkEstimates,
        benchmark: rawLine,
        priorLine,
        aggError: priorMean,
        s4Error: currentShrunk,
        gap: rawObserved - currentShrunk,
      }
    } else {
      // Simpson's paradox: 2 strata (Stratum 1 = Simple, Stratum 2 = Complex)
      // Group A (Slice 1): Stratum 1 rate 15%, Stratum 2 rate 40%. Aggregate 18% (80% simple)
      // Group B (Slice 2): Stratum 1 rate 25%, Stratum 2 rate 50%. Aggregate 45% (80% complex)
      const xIdx = [1, 2]
      // Aggregate rates
      const aggRates = [18.0, 45.0]
      // Within Stratum 1 (Simple cases): Group A = 15%, Group B = 22%
      // Within Stratum 2 (Complex cases): Group A = 38%, Group B = 48%
      const stratum1 = [15.0, 22.0]

      return {
        x: xIdx,
        y: aggRates,
        benchmark: stratum1,
        aggError: 18.0,
        s4Error: 45.0,
        gap: 27.0,
      }
    }
  }, [analysisMode, thinSampleSize, intersectionalDifficulty])

  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: analysisMode === 'disparity' ? 'Global Aggregate Error' : 'Baseline / Stratum Reference',
              x: results.x,
              y: results.benchmark,
              colour: t.tab2,
              width: 1.8,
              dash: 'dashed',
            },
          ]),
          points([
            {
              name: 'Disaggregated Slice Metrics',
              x: results.x,
              y: results.y,
              colour: results.gap > 15 && analysisMode === 'disparity' ? t.tab1 : t.tab0,
              size: 8,
            },
          ]),
          ...(analysisMode === 'shrinkage'
            ? [
                lines([
                  { name: 'Empirical Bayes Shrinkage Curve', x: results.x, y: results.y, colour: t.tab0, width: 2.5 },
                ]),
              ]
            : []),
        ],
        {
          figure: fig,
          title: 'Slice Analysis Profile',
          x: {
            label:
              analysisMode === 'disparity'
                ? 'Data Slices (1: Majority A, 2: Majority B, 3: Small Enterprise, 4: Intersectional Cohort)'
                : analysisMode === 'shrinkage'
                  ? 'Subgroup Sample Size ($N$)'
                  : 'Demographic Group (1: Group Alpha, 2: Group Beta)',
            limits: (analysisMode === 'disparity'
              ? [0.5, 4.5]
              : analysisMode === 'shrinkage'
                ? [0, 105]
                : [0.5, 2.5]) as [number, number],
          },
          y: {
            label:
              analysisMode === 'disparity'
                ? 'Error Rate (%)'
                : analysisMode === 'shrinkage'
                  ? 'Estimated Subgroup Error Rate (%)'
                  : 'Positive Outcome Rate (%)',
            limits: [0, 60] as [number, number],
          },
        },
      ),
    [analysisMode, results, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Disaggregated Subgroup and Slice Analysis Explorer"
      caption="Evaluating models across disaggregated data slices exposes masked disparities where strong aggregate metrics conceal severe error rates in intersectional minority cohorts and thin slices."
      controls={
        <>
          <Select
            label="slice analysis lens"
            value={analysisMode}
            options={ANALYSIS_MODE_OPTIONS}
            onChange={(v) => set({ analysisMode: v })}
          />
          <NumberField
            label="thin subgroup sample size ($N_c$)"
            value={thinSampleSize}
            onChange={(v) => set({ thinSampleSize: v })}
            min={5}
            max={80}
            step={5}
            integer
          />
          <NumberField
            label="minority subgroup relative difficulty multiplier"
            value={intersectionalDifficulty}
            onChange={(v) => set({ intersectionalDifficulty: v })}
            min={1.0}
            max={3.5}
            step={0.2}
          />
        </>
      }
      readouts={[
        ...(analysisMode === 'disparity'
          ? [
              { label: 'Aggregate Error Rate', value: `${results.aggError.toFixed(1)}%` },
              { label: 'Intersectional Slice Error (S4)', value: `${results.s4Error.toFixed(1)}%` },
              {
                label: (
                  <span className="inline-flex items-center gap-1.5">
                    <span
                      aria-hidden
                      className="size-2 shrink-0 rounded-full"
                      style={{ background: results.gap > 15 ? t.tab7 : t.tab0 }}
                    />
                    {'Disparity Gap'}
                  </span>
                ),
                value: `+${results.gap.toFixed(1)}% pts`,
              },
            ]
          : []),
        ...(analysisMode === 'shrinkage'
          ? [
              { label: 'Raw Slice Mean ($N = 15$)', value: '24.0% (Uncertain)' },
              { label: 'Empirical Bayes Shrunk Mean', value: `${results.s4Error.toFixed(1)}%` },
              { label: 'Shrinkage toward Prior', value: `-${results.gap.toFixed(1)}% pts` },
            ]
          : []),
        ...(analysisMode === 'simpsons'
          ? [
              { label: 'Aggregate Group Alpha', value: '18.0% positive' },
              { label: 'Aggregate Group Beta', value: '45.0% positive' },
              { label: 'Paradox Status', value: 'Inversion caused by unequal case complexity mix' },
            ]
          : []),
      ]}
    >
      <ResponsiveChart aspect={2} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
