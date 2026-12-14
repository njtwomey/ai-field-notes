import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'

type DiagnosticViewOption = 'volume' | 'step_drift' | 'file_order'

const DIAGNOSTIC_VIEW_OPTIONS: { value: DiagnosticViewOption; label: string }[] = [
  { value: 'volume', label: 'Volume & Outages (Gaps, Weekend Dips, Backfill Spikes)' },
  { value: 'step_drift', label: 'Feature Step Drift (Distributional Jumps Across Days)' },
  { value: 'file_order', label: 'File Order Artifacts (Accidental Sorting & Clumping)' },
]

export function TemporalProfilingVisualizer() {
  const { values, set } = useParams({
    diagnosticView: 'volume' as DiagnosticViewOption,
    outageLength: 2,
    stepShift: 1.8,
    sortSeverity: 0.8,
  })

  const { diagnosticView, outageLength, stepShift, sortSeverity } = values

  const results = useMemo(() => {
    if (diagnosticView === 'volume') {
      const days = Array.from({ length: 30 }, (_, i) => i + 1)
      const baseDaily = 1000
      const volumes = days.map((d) => {
        // Day of week seasonality: day 6, 7, 13, 14, 20, 21, 27, 28 are weekends
        const isWeekend = d % 7 === 6 || d % 7 === 0
        let vol = isWeekend ? baseDaily * 0.45 : baseDaily

        // Outage window starting at day 15
        if (outageLength > 0 && d >= 15 && d < 15 + outageLength) {
          vol = 0
        } else if (outageLength > 0 && d === 15 + outageLength) {
          // Catch-up backfill burst
          vol += outageLength * baseDaily * 0.9
        }
        return vol
      })

      const expected = days.map((d) => (d % 7 === 6 || d % 7 === 0 ? baseDaily * 0.45 : baseDaily))

      return {
        x: days,
        y: volumes,
        baseline: expected,
        alert: outageLength > 0 ? `Outage: ${outageLength} day(s) missing records` : 'Nominal ingestion stream',
      }
    } else if (diagnosticView === 'step_drift') {
      const days = Array.from({ length: 30 }, (_, i) => i + 1)
      const baseMean = 10.0
      const means = days.map((d) => {
        // Step jump occurs at day 16 (e.g. app update / sensor swap)
        const shift = d >= 16 ? stepShift * 3.5 : 0
        const noise = Math.sin(d * 1.5) * 0.4
        return baseMean + shift + noise
      })

      const preMeanLine = days.map(() => baseMean)

      return {
        x: days,
        y: means,
        baseline: preMeanLine,
        alert:
          stepShift > 1.0
            ? `Significant step shift at Day 16 (+${(stepShift * 3.5).toFixed(1)} units)`
            : 'Stable rolling mean',
      }
    } else {
      // file_order: 100 row index buckets across the raw file
      const buckets = Array.from({ length: 30 }, (_, i) => i + 1)
      const targetRate = buckets.map((b) => {
        // If sortSeverity = 0, flat 20% target rate
        // If sortSeverity = 1, file begins with 0% target and surges to 80% at end
        const norm = (b - 1) / 29
        const sortedTrend = norm * 60
        const mixed = 20 * (1 - sortSeverity) + sortedTrend * sortSeverity
        return Math.max(0, Math.min(100, mixed))
      })

      const neutral = buckets.map(() => 20)

      return {
        x: buckets,
        y: targetRate,
        baseline: neutral,
        alert:
          sortSeverity > 0.4
            ? 'CRITICAL: File ordered by target/time! Sequential split invalid'
            : 'Random row ordering',
      }
    }
  }, [diagnosticView, outageLength, stepShift, sortSeverity])

  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'Nominal Baseline', x: results.x, y: results.baseline, colour: t.tab2, width: 1.5, dash: 'dashed' },
          ]),
          lines([{ name: 'Observed Profile', x: results.x, y: results.y, colour: t.tab0, width: 2.5 }]),
          points([
            {
              name: 'Daily Samples',
              x: results.x,
              y: results.y,
              colour: diagnosticView === 'file_order' && sortSeverity > 0.4 ? t.tab1 : t.tab0,
              size: 6,
            },
          ]),
        ],
        {
          figure: fig,
          title: 'Temporal Profile Diagnostics',
          x: {
            label:
              diagnosticView === 'file_order'
                ? 'Physical File Position (Row Percentile / Batch)'
                : 'Chronological Day Index (1 to 30)',
            limits: [0.5, 30.5] as [number, number],
          },
          y: {
            label:
              diagnosticView === 'volume'
                ? 'Daily Ingested Row Count'
                : diagnosticView === 'step_drift'
                  ? 'Feature Mean (Tracking Window)'
                  : 'Positive Target Proportion (%)',
            limits: (diagnosticView === 'volume' ? [0, 4500] : diagnosticView === 'step_drift' ? [5, 25] : [0, 80]) as [
              number,
              number,
            ],
          },
        },
      ),
    [results, diagnosticView, sortSeverity, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Temporal and Order Profiling Diagnostic Explorer"
      caption="Profiling data across chronological timestamps and physical file index detects pipeline outages, late-arriving backfills, sudden feature shifts, and catastrophic row ordering artifacts."
      controls={
        <>
          <Select
            label="temporal profiling diagnostic"
            value={diagnosticView}
            options={DIAGNOSTIC_VIEW_OPTIONS}
            onChange={(v) => set({ diagnosticView: v })}
          />
          <NumberField
            label="pipeline outage length (days)"
            value={outageLength}
            onChange={(v) => set({ outageLength: v })}
            min={0}
            max={4}
            step={1}
            integer
          />
          <NumberField
            label="sensor recalibration shift magnitude ($\sigma$)"
            value={stepShift}
            onChange={(v) => set({ stepShift: v })}
            min={0.0}
            max={3.0}
            step={0.2}
          />
          <NumberField
            label="file sorting correlation with target"
            value={sortSeverity}
            onChange={(v) => set({ sortSeverity: v })}
            min={0.0}
            max={1.0}
            step={0.1}
          />
        </>
      }
      readouts={[
        ...(diagnosticView === 'volume'
          ? [
              { label: 'Pipeline Status', value: results.alert },
              {
                label: 'Backfill Spike',
                value: outageLength > 0 ? `+${(outageLength * 900).toFixed(0)} rows queued` : 'Smooth ingestion',
              },
            ]
          : []),
        ...(diagnosticView === 'step_drift'
          ? [
              { label: 'Drift Severity', value: results.alert },
              {
                label: 'Recalibration Impact',
                value: stepShift > 1.0 ? 'Requires regime segmentation or normalization' : 'Within normal variance',
              },
            ]
          : []),
        ...(diagnosticView === 'file_order'
          ? [
              { label: 'Ordering Risk', value: results.alert },
              {
                label: 'Split Safety',
                value:
                  sortSeverity > 0.4
                    ? 'Sequential split causes massive train/test covariate shift'
                    : 'Safe for splitting',
              },
            ]
          : []),
      ]}
    >
      <ResponsiveChart aspect={2} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
