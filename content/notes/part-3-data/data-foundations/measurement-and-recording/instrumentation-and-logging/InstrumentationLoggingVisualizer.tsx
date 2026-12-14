import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'

type TimeDomain = 'event_vs_proc' | 'temporal_inversion'

const TIME_DOMAIN_OPTIONS: { value: TimeDomain; label: string }[] = [
  { value: 'event_vs_proc', label: 'Event Time vs Ingestion / Processing Time' },
  { value: 'temporal_inversion', label: 'Watermark Lag Buffer & Late Arrival Threshold' },
]

export function InstrumentationLoggingVisualizer() {
  const { values, set } = useParams({ timeDomain: 'event_vs_proc' as TimeDomain, watermarkLag: 6 })

  const results = useMemo(() => {
    // 10 user interaction events
    const indices = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    const eventTimes = [2, 4, 5, 8, 9, 11, 13, 15, 17, 20] // minutes
    // Variable network/offline delay for mobile telemetry
    const delays = [1, 8, 2, 1, 14, 2, 1, 9, 2, 3] // event 2 and 5 have severe mobile connection latency!
    const procTimes = eventTimes.map((et, idx) => et + delays[idx])

    const maxLag = values.watermarkLag
    let timelyCount = 0
    let lateDroppedCount = 0
    let inversionCount = 0

    // Watermark threshold relative to current processing time
    const watermarkBound = eventTimes.map((et) => et + maxLag)

    delays.forEach((d) => {
      if (d <= maxLag) timelyCount += 1
      else lateDroppedCount += 1
    })

    // Count order inversions: event j occurred after i, but was processed before i
    for (let i = 0; i < indices.length; i += 1) {
      for (let j = i + 1; j < indices.length; j += 1) {
        if (eventTimes[i] < eventTimes[j] && procTimes[i] > procTimes[j]) {
          inversionCount += 1
        }
      }
    }

    const maxSkew = Math.max(...delays)

    return {
      indices,
      eventTimes,
      procTimes,
      watermarkBound,
      maxSkew,
      timelyCount,
      lateDroppedCount,
      inversionCount,
    }
  }, [values.watermarkLag])

  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([
            {
              name: 'True Event Time (Client Clock)',
              x: results.indices,
              y: results.eventTimes,
              colour: t.tab0,
              size: 8,
            },
          ]),
          points([
            {
              name: 'Processing Time (Server Arrival)',
              x: results.indices,
              y: results.procTimes,
              colour: t.tab1,
              size: 8,
            },
          ]),
          lines([
            {
              name: 'Watermark Threshold (Event + Lag)',
              x: results.indices,
              y: results.watermarkBound,
              colour: t.tab2,
              width: 2,
              dash: 'dashed',
            },
          ]),
        ],
        {
          figure: fig,
          title: 'Temporal Trajectories: Physical Occurrence vs Server Receipt',
          x: { label: 'Interaction Event Sequence (1 to 10)', limits: [0.5, 10.5] },
          y: { label: 'Timeline (Minutes)', limits: [0, 32] },
        },
      ),
    [results, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Event Time, Processing Time Skew and Out-of-Order Logging"
      caption="Ten events with their time of occurrence on the client clock (blue) and their time of arrival at the server (orange), in minutes, with the watermark, each event time plus the allowed lateness $\delta$ (green, dashed). Events 2, 5 and 8 arrive 8, 14 and 9 minutes late, after events that happened later, so ordering by arrival time inverts pairs of events; an event whose orange marker lies above the watermark arrives too late for its window and is dropped. The readouts count the inverted pairs and the events captured and dropped for the chosen lateness."
      controls={
        <>
          <Select
            label="telemetry perspective"
            value={values.timeDomain}
            options={TIME_DOMAIN_OPTIONS}
            onChange={(v) => set({ timeDomain: v })}
          />
          <NumberField
            label="watermark allowable lateness buffer $\delta$ (minutes)"
            value={values.watermarkLag}
            onChange={(v) => set({ watermarkLag: v })}
            min={2}
            max={12}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'Max Network Latency', value: `${results.maxSkew} minutes` },
        { label: 'Temporal Inversions', value: `${results.inversionCount} out-of-order pairs` },
        { label: 'Watermark Captured', value: `${results.timelyCount} / 10 events captured` },
        { label: 'Dropped Late Data', value: `${results.lateDroppedCount} events exceed watermark` },
      ]}
    >
      <ResponsiveChart aspect={2} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
