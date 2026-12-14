import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'

type ProcessingMode = 'watermark' | 'late_data' | 'lambda_reconcile'

const PROCESSING_MODE_OPTIONS: { value: ProcessingMode; label: string }[] = [
  {
    value: 'watermark',
    label: 'Event-Time Watermark Slack (Akidau et al. 2015: Completeness vs trigger latency)',
  },
  { value: 'late_data', label: 'Late Event Dropping (Strict allowed lateness window)' },
  { value: 'lambda_reconcile', label: 'Batch vs Streaming Reconciliation (Lambda architecture dual-path)' },
]

export function BatchStreamProcessingVisualizer() {
  const { values, set } = useParams({ processingMode: 'watermark' as ProcessingMode, slackMinutes: 15 })
  const { processingMode, slackMinutes } = values

  const results = useMemo(() => {
    // Generate completeness curves across slack tau in [1, 60] minutes
    const tauGrid: number[] = []
    const completenessGrid: number[] = []

    for (let t = 1; t <= 60; t += 2) {
      tauGrid.push(t)
      // Event arrival distribution follows heavy-tailed log-normal / exponential
      const comp = Math.min(99.9, 100.0 * (1.0 - 0.45 * Math.exp(-0.08 * t)))
      completenessGrid.push(comp)
    }

    const t = slackMinutes
    const currentCompleteness = Math.min(99.9, 100.0 * (1.0 - 0.45 * Math.exp(-0.08 * t)))
    const droppedLatePct = 100.0 - currentCompleteness
    const triggerDelay = t + 1.2

    let reconciliationStatus = ''
    if (processingMode === 'watermark') {
      reconciliationStatus =
        currentCompleteness >= 95.0
          ? 'High Completeness (Watermark bounds late events)'
          : 'Premature Watermark (High late event drop rate)'
    } else if (processingMode === 'late_data') {
      reconciliationStatus = `Dropped events: ${droppedLatePct.toFixed(1)}% permanently discarded`
    } else {
      reconciliationStatus = `Batch/Stream disagreement: ${(droppedLatePct * 0.8).toFixed(1)}% discrepancy until nightly batch reconciliation`
    }

    return {
      tauGrid,
      completenessGrid,
      currentTau: t,
      currentCompleteness,
      droppedLatePct,
      triggerDelay,
      reconciliationStatus,
    }
  }, [processingMode, slackMinutes])

  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'window completeness (%)',
              x: results.tauGrid,
              y: results.completenessGrid,
              colour: t.tab0,
              width: 2.5,
            },
          ]),
          points([
            {
              name: 'current watermark operating point',
              x: [results.currentTau],
              y: [results.currentCompleteness],
              colour: t.tab0,
              size: 6,
            },
          ]),
        ],
        {
          figure: fig,
          title: 'Stream window completeness vs watermark delay slack',
          x: { label: 'watermark allowed lateness slack $\\tau$ (minutes)', limits: [1, 60] },
          y: { label: 'stream window event completeness (%)', limits: [50, 102] },
        },
      ),
    [results, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Batch and stream processing: event time, watermarks, and window completeness"
      caption="The share of a window's events that have arrived when the watermark closes it, against the allowed lateness $\tau$ in minutes (blue), from an illustrative curve that starts near 58% and passes 95% at about 28 minutes; the marker shows the chosen lateness, with which the window fires $\tau + 1.2$ minutes after its events. The selector chooses which consequence of the missing events the readouts describe: the watermark's completeness, the events dropped as late, or the disagreement between the streaming value and the nightly batch value."
      controls={
        <>
          <Select
            label="stream processing regime"
            value={processingMode}
            options={PROCESSING_MODE_OPTIONS}
            onChange={(v) => set({ processingMode: v })}
          />
          <NumberField
            label="watermark allowed lateness slack $\tau$ (minutes)"
            value={slackMinutes}
            onChange={(v) => set({ slackMinutes: v })}
            min={1}
            max={60}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'window completeness', value: `${results.currentCompleteness.toFixed(1)}% of events captured` },
        { label: 'window trigger latency', value: `${results.triggerDelay.toFixed(1)} minutes after event time` },
        { label: 'batch vs stream alignment', value: results.reconciliationStatus },
      ]}
    >
      <ResponsiveChart aspect={2} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
