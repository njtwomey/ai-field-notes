import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, Select, useParams, useTokens } from 'omai-render/react'

type Architecture = 'batch_precomputed' | 'streaming_near_realtime' | 'on_demand'

const ARCHITECTURE_OPTIONS: { value: Architecture; label: string }[] = [
  {
    value: 'streaming_near_realtime',
    label: 'Streaming Near-Real-Time (Kafka/Flink to KV Store: staleness < 1 min, latency ~8ms)',
  },
  {
    value: 'batch_precomputed',
    label: 'Batch Precomputed (Nightly ETL to KV Store: staleness ~12-24h, latency ~1.5ms)',
  },
  {
    value: 'on_demand',
    label: 'On-Demand Request-Time (Python/C++ compute in API: staleness 0s, latency ~65ms)',
  },
]

export function FeatureFreshnessVisualizer() {
  const { values, set } = useParams({ architecture: 'streaming_near_realtime' as Architecture, stalenessHours: 1.0 })
  const { architecture, stalenessHours } = values

  const results = useMemo(() => {
    // Generate AUC degradation curve as staleness tau increases from 0 to 48h
    const tauGrid: number[] = []
    const aucGrid: number[] = []

    for (let t = 0.1; t <= 48.0; t += 1.0) {
      tauGrid.push(t)
      // Exponential decay of temporal feature value
      const auc = 0.5 + 0.38 * Math.exp(-0.06 * t)
      aucGrid.push(auc)
    }

    const t = stalenessHours
    let p99LatencyMs = 0
    let effectiveAuc = 0.5 + 0.38 * Math.exp(-0.06 * t)
    let slaStatus = ''

    if (architecture === 'batch_precomputed') {
      p99LatencyMs = 1.8
      slaStatus = 'Low Latency (<2ms), High Information Staleness'
    } else if (architecture === 'streaming_near_realtime') {
      p99LatencyMs = 7.5
      slaStatus = 'Balanced Architecture (SLA Compliant with Fresh Features)'
    } else {
      p99LatencyMs = 68.0
      slaStatus = 'High Compute Latency (Risk of Timeout on SLA < 50ms)'
    }

    return {
      tauGrid,
      aucGrid,
      currentTau: t,
      effectiveAuc,
      p99LatencyMs,
      slaStatus,
    }
  }, [architecture, stalenessHours])

  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'AUC decay curve', x: results.tauGrid, y: results.aucGrid, colour: t.tab0, width: 2.5 }]),
          points([
            {
              name: 'current operational freshness',
              x: [results.currentTau],
              y: [results.effectiveAuc],
              colour: t.tab0,
              size: 6,
            },
          ]),
        ],
        {
          figure: fig,
          title: 'Predictive utility decay vs feature staleness (hours)',
          x: { label: 'feature staleness / lag tau (hours)', limits: [0, 48] },
          y: { label: 'model predictive accuracy (AUC)', limits: [0.5, 0.9] },
        },
      ),
    [results, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Feature freshness, serving latency budgets, and model accuracy decay"
      caption="Evaluating the trade-offs of feature freshness in production serving (Polyzotis et al. 2018, Zinkevich 2017). Highly dynamic behavioral features (e.g. click sequence, session intent, inventory count) decay in predictive power as staleness tau grows. Batch precomputation delivers ultra-low serving latency (<2ms) via key-value caches but serves stale features. On-demand compute eliminates staleness but risks breaching strict P99 latency budgets. Streaming near-real-time pipelines balance latency against freshness."
      controls={
        <>
          <Select
            label="feature computation architecture"
            value={architecture}
            options={ARCHITECTURE_OPTIONS}
            onChange={(v) => set({ architecture: v })}
          />
          <NumberField
            label="feature staleness / ingestion lag (hours)"
            value={stalenessHours}
            onChange={(v) => set({ stalenessHours: v })}
            min={0.1}
            max={48.0}
            step={0.5}
          />
        </>
      }
      readouts={[
        { label: 'P99 lookup latency', value: `${results.p99LatencyMs.toFixed(1)} ms` },
        { label: 'predictive performance', value: `${results.effectiveAuc.toFixed(3)} AUC` },
        { label: 'operational posture', value: results.slaStatus },
      ]}
    >
      <ResponsiveChart aspect={2} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
