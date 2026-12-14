import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  Select,
} from 'omai-render/react'

type VisualizerMode = 'maturity' | 'censoring_trap' | 'thresholds'

const VISUALIZER_MODE_OPTIONS: { value: VisualizerMode; label: string }[] = [
  { value: 'maturity', label: 'Cumulative Label Maturity (Window Length vs Completeness)' },
  { value: 'censoring_trap', label: 'Immature Cohort Truncation (Exclusions vs Artificial Depression)' },
  { value: 'thresholds', label: 'Definition Sensitivity (Delinquency Stringency vs Base Rate)' },
]

type FilterImmature = 'yes' | 'no'

const FILTER_IMMATURE_OPTIONS: { value: FilterImmature; label: string }[] = [
  { value: 'yes', label: 'Filter Immature Cohorts (Clean Training Set)' },
  { value: 'no', label: 'Keep Immature Cohorts (Severe Zero-Label Bias)' },
]

export function LabelDefinitionVisualizer() {
  const { values, set } = useParams({
    visualizerMode: 'maturity' as VisualizerMode,
    windowDays: 30,
    filterImmature: 'yes' as FilterImmature,
  })

  const { visualizerMode, windowDays, filterImmature } = values

  const results = useMemo(() => {
    if (visualizerMode === 'maturity') {
      // Days from prediction: 1 to 90
      const days = Array.from({ length: 90 }, (_, i) => i + 1)
      // Lognormal cumulative conversion curve reaching 15% asymptotically
      const maxRate = 16.0
      const cumRates = days.map((d) => {
        // e.g. CDF of lognormal with median ~ 12 days
        const frac = 1 - Math.exp(-Math.pow(d / 18, 0.75))
        return maxRate * frac
      })

      // Completeness at chosen windowDays
      const chosenFrac = 1 - Math.exp(-Math.pow(windowDays / 18, 0.75))
      const capturedRate = maxRate * chosenFrac
      const completenessPct = (chosenFrac * 100).toFixed(1)

      return {
        x: days,
        y: cumRates,
        baseline: days.map(() => maxRate),
        baselineName: 'Lifetime Positive Rate',
        obs: { x: [] as number[], y: [] as number[] },
        marker: { x: windowDays, y: capturedRate } as null | { x: number; y: number },
        stat1: `${capturedRate.toFixed(1)}% positive rate`,
        stat2: `${completenessPct}% of lifetime conversions captured`,
        warning:
          windowDays < 21 ? 'Short window misses >30% of slow-maturing positive events' : 'Balanced maturity capture',
      }
    } else if (visualizerMode === 'censoring_trap') {
      // 12 monthly cohorts: month 1 (oldest, fully mature) to month 12 (today, completely immature)
      const months = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
      const trueBase = 15.0

      const allRates = months.map((m) => {
        // Older months (1 to 8) are fully mature (> 90 days old)
        if (m <= 8) return trueBase
        // Recent months 9 to 12: uncompleted outcome windows naively counted as negatives
        const ageMonths = 12 - m
        return trueBase * (ageMonths / 4.0)
      })
      // Filtering drops the immature cohorts (months 9 to 12) from the training set
      const kept = months.filter((m) => filterImmature === 'no' || m <= 8)
      const rates = kept.map((m) => allRates[m - 1])

      const expected = months.map(() => trueBase)

      return {
        x: kept,
        y: rates,
        baseline: expected,
        baselineName: 'True Positive Rate',
        obs: { x: kept, y: rates },
        marker: null as null | { x: number; y: number },
        stat1: filterImmature === 'yes' ? 'Immature cohorts masked' : 'Unfiltered recent data included',
        stat2:
          filterImmature === 'yes'
            ? `${trueBase.toFixed(1)}% uncorrupted rate`
            : `Depressed down to ${allRates[11].toFixed(1)}% in Month 12`,
        warning:
          filterImmature === 'no'
            ? 'CRITICAL TRAP: Uncompleted outcome windows falsely labeled as negatives (0)'
            : 'Correctly quarantined trailing edge',
      }
    } else {
      // Stringency thresholds:
      // T1: 7-day late payment (18.5% rate)
      // T2: 30-day delinquency (11.2% rate)
      // T3: 60-day delinquency (5.4% rate)
      // T4: 90-day formal default (1.8% rate)
      // T5: 180-day charge-off (0.6% rate)
      const thresholds = [1, 2, 3, 4, 5]
      const rates = [18.5, 11.2, 5.4, 1.8, 0.6]
      const neutral = thresholds.map(() => 5.0)

      return {
        x: thresholds,
        y: rates,
        baseline: neutral,
        baselineName: 'Reference Rate (5%)',
        obs: { x: thresholds, y: rates },
        marker: null as null | { x: number; y: number },
        stat1: `Base rate ranges from ${rates[0].toFixed(1)}% to ${rates[rates.length - 1].toFixed(1)}%`,
        stat2: `Class imbalance shifts from ${((100 - rates[0]) / rates[0]).toFixed(1)}:1 to ${Math.round((100 - rates[rates.length - 1]) / rates[rates.length - 1])}:1`,
        warning: 'Align label stringency with intervention economics, not arbitrary calendar thresholds',
      }
    }
  }, [visualizerMode, windowDays, filterImmature])

  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: results.baselineName,
              x: visualizerMode === 'censoring_trap' ? [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12] : results.x,
              y: results.baseline,
              colour: t.tab2,
              width: 1.8,
              dash: 'dashed',
            },
          ]),
          lines([{ name: 'Observed Positive Prevalence', x: results.x, y: results.y, colour: t.tab0, width: 2.5 }]),
          ...(results.obs.x.length > 0
            ? [
                points([
                  {
                    name: 'Observation Points',
                    x: results.obs.x,
                    y: results.obs.y,
                    colour: visualizerMode === 'censoring_trap' && filterImmature === 'no' ? t.tab1 : t.tab0,
                    size: 7,
                  },
                ]),
              ]
            : []),
          ...(results.marker
            ? [
                points([
                  {
                    name: 'chosen window',
                    x: [results.marker.x],
                    y: [results.marker.y],
                    colour: t.fg,
                    symbol: 'diamond',
                    size: 10,
                  },
                ]),
              ]
            : []),
        ],
        {
          figure: fig,
          title: 'Label Definition Trajectory',
          x: {
            label:
              visualizerMode === 'maturity'
                ? 'Observation Elapsed Days After Event ($t_{\\text{pred}}$)'
                : visualizerMode === 'censoring_trap'
                  ? 'Historical Monthly Ingestion Cohort (1: Oldest, 12: Current Month)'
                  : 'Outcome Definition Stringency (1: 7d Late, 2: 30d, 3: 60d, 4: 90d Default, 5: Charge-Off)',
            limits:
              visualizerMode === 'maturity' ? [0, 95] : visualizerMode === 'censoring_trap' ? [0.5, 12.5] : [0.5, 5.5],
          },
          y: { label: 'Observed Positive Target Rate (%)', limits: [0, 22] },
        },
      ),
    [results, visualizerMode, filterImmature, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Label Definition & Outcome Horizon Explorer"
      caption="Three views, chosen with the selector, each drawn from illustrative curves. Maturity: the share of events labelled positive against the days allowed for the outcome (blue), still rising at 90 days, against the lifetime rate of 16% (green, dashed); the ink diamond marks the chosen window, and the orange line can be dragged to change it. Immature cohorts: the positive rate of twelve monthly cohorts (blue) against the true rate of 15% (green, dashed); when the immature cohorts are kept, the four most recent ones have not had time to show their outcomes, their rate falls towards zero and the markers turn orange; when they are filtered, those four months are dropped. Definition sensitivity: the positive rate under five definitions of default, from 7 days late to charge-off (blue), against 5% (green, dashed)."
      controls={
        <>
          <Select
            label="label definition diagnostic"
            value={values.visualizerMode}
            options={VISUALIZER_MODE_OPTIONS}
            onChange={(v) => set({ visualizerMode: v })}
          />
          <NumberField
            label="outcome window observation horizon (days)"
            value={values.windowDays}
            onChange={(v) => set({ windowDays: v })}
            min={7}
            max={90}
            step={7}
            integer
          />
          <Select
            label="immature cohort filtering"
            value={values.filterImmature}
            options={FILTER_IMMATURE_OPTIONS}
            onChange={(v) => set({ filterImmature: v })}
          />
        </>
      }
      readouts={[
        { label: 'Definition Metric', value: results.stat1 },
        { label: 'Target State', value: results.stat2 },
        {
          label: 'Operational Warning',
          value: results.warning,
        },
      ]}
    >
      <ResponsiveChart
        aspect={2}
        narrowAspect={1.4}
        build={build}
        overlay={
          visualizerMode === 'maturity' ? (
            <DraggableLine
              colour={t.tab1}
              axis="x"
              value={windowDays}
              onChange={(v) => set({ windowDays: Math.min(90, Math.max(7, Math.round(v / 7) * 7)) })}
              min={7}
              max={90}
              step={7}
              label="outcome window"
            />
          ) : undefined
        }
      />
    </FigureFrame>
  )
}
