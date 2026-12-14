import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  Select,
  useParams,
  useTokens,
} from 'omai-render/react'

type ProcessingMode = 'watermark' | 'late_data' | 'lambda_reconcile'

const PROCESSING_MODE_OPTIONS: { value: ProcessingMode; label: string }[] = [
  {
    value: 'watermark',
    label: 'Event-Time Watermark Slack (Akidau et al. 2015: Completeness vs trigger latency)',
  },
  { value: 'late_data', label: 'Late Event Dropping (Strict allowed lateness window)' },
  { value: 'lambda_reconcile', label: 'Batch vs Streaming Reconciliation (Lambda architecture dual-path)' },
]

const completeness = (tau: number) => Math.min(99.9, 100.0 * (1.0 - 0.45 * Math.exp(-0.08 * tau)))

const VIEW: Record<ProcessingMode, { title: string; y: string; curve: string }> = {
  watermark: {
    title: 'Stream window completeness vs allowed lateness',
    y: 'events in the window when it fires (%)',
    curve: 'stream window completeness',
  },
  late_data: {
    title: 'Events dropped as late vs allowed lateness',
    y: 'events dropped as late (%)',
    curve: 'events dropped as late',
  },
  lambda_reconcile: {
    title: 'Streaming value vs nightly batch value',
    y: 'events counted (% of the batch value)',
    curve: 'streaming value',
  },
}

export function BatchStreamProcessingVisualizer() {
  const { values, set } = useParams({ processingMode: 'watermark' as ProcessingMode, slackMinutes: 15 })
  const { processingMode, slackMinutes } = values

  const results = useMemo(() => {
    const tauGrid: number[] = []
    const completenessGrid: number[] = []
    for (let tau = 1; tau <= 60; tau += 1) {
      tauGrid.push(tau)
      completenessGrid.push(completeness(tau))
    }
    const currentCompleteness = completeness(slackMinutes)
    const droppedLatePct = 100.0 - currentCompleteness
    const triggerDelay = slackMinutes + 1.2
    const tau95 = Math.log(0.45 / 0.05) / 0.08

    let status = ''
    if (processingMode === 'watermark') {
      status =
        currentCompleteness >= 95.0
          ? 'at least 95% of events in the window when it fires'
          : `watermark fires early: below 95% until tau = ${Math.ceil(tau95)} minutes`
    } else if (processingMode === 'late_data') {
      status = `${droppedLatePct.toFixed(1)}% of events permanently discarded`
    } else {
      status = `streaming value ${droppedLatePct.toFixed(1)}% below the batch value until the nightly batch reconciles it`
    }

    const curve = processingMode === 'late_data' ? completenessGrid.map((c) => 100 - c) : completenessGrid
    const current = processingMode === 'late_data' ? droppedLatePct : currentCompleteness
    return { tauGrid, curve, current, currentCompleteness, triggerDelay, status }
  }, [processingMode, slackMinutes])

  const t = useTokens()
  const view = VIEW[processingMode]
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            ...(processingMode === 'lambda_reconcile'
              ? [
                  {
                    name: 'nightly batch value',
                    x: [1, 60],
                    y: [100, 100],
                    colour: t.tab2,
                    width: 2,
                    dash: 'dashed' as const,
                  },
                ]
              : []),
            { name: view.curve, x: results.tauGrid, y: results.curve, colour: t.tab0, width: 2.5 },
          ]),
          points([
            {
              name: 'chosen allowed lateness',
              x: [slackMinutes],
              y: [results.current],
              colour: t.fg,
              symbol: 'diamond',
              size: 10,
            },
          ]),
        ],
        {
          figure: fig,
          title: view.title,
          x: { label: 'allowed lateness $\\tau$ (minutes)', limits: [1, 60] },
          y: { label: view.y, limits: processingMode === 'late_data' ? [0, 45] : [50, 102] },
        },
      ),
    [results, t, view, processingMode, slackMinutes],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Batch and stream processing: event time, watermarks, and window completeness"
      caption="The share of a window's events that have arrived when the watermark closes it, against the allowed lateness $\tau$ in minutes, from an illustrative curve that starts near 58% and passes 95% at about 28 minutes. The selector chooses what the blue curve shows: the window's completeness, the events dropped as late (the complement), or the streaming value against the nightly batch value (green dashed), which counts every event. The ink diamond marks the chosen lateness, with which the window fires $\tau + 1.2$ minutes after its events; drag the orange line to change it."
      controls={
        <>
          <Select
            label="stream processing regime"
            value={processingMode}
            options={PROCESSING_MODE_OPTIONS}
            onChange={(v) => set({ processingMode: v })}
          />
          <NumberField
            label="allowed lateness $\tau$ (minutes)"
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
        { label: 'consequence', value: results.status },
      ]}
    >
      <ResponsiveChart
        aspect={2}
        narrowAspect={1.4}
        build={build}
        overlay={
          <DraggableLine
            colour={t.tab1}
            axis="x"
            value={slackMinutes}
            onChange={(v) => set({ slackMinutes: Math.round(v) })}
            min={1}
            max={60}
            step={1}
            label="allowed lateness tau"
          />
        }
      />
    </FigureFrame>
  )
}
