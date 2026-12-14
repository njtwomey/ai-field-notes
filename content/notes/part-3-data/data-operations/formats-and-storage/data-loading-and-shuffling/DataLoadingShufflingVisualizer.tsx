import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'

type Strategy = 'length_bucketing' | 'naive_batching' | 'shuffle_window'

const STRATEGY_OPTIONS: { value: Strategy; label: string }[] = [
  {
    value: 'length_bucketing',
    label: 'Length Bucketing (Sort & cluster variable sequences: slashes padding waste)',
  },
  {
    value: 'naive_batching',
    label: 'Naive Uniform Batching (Random batching padded to batch max: heavy padding)',
  },
  { value: 'shuffle_window', label: 'Shuffle Window Buffer (In-memory ring buffer vs correlation decay)' },
]

export function DataLoadingShufflingVisualizer() {
  const { values, set } = useParams({ strategy: 'length_bucketing' as Strategy, parameterLevel: 8 })
  const { strategy, parameterLevel } = values

  const results = useMemo(() => {
    // Generate padding overhead or autocorrelation decay across sequence index or lag
    const xGrid: number[] = []
    const yGrid: number[] = []

    const K = parameterLevel

    for (let i = 1; i <= 16; i += 1) {
      xGrid.push(i)
      let metric = 0

      if (strategy === 'length_bucketing') {
        // As bucket count K increases, padding waste drops toward zero
        // Curve plotted against bucket count i in [1, 16]
        metric = 55.0 * Math.exp(-0.25 * (i - 1)) + 5.0
      } else if (strategy === 'naive_batching') {
        // Constant high padding waste ~55-60% across naive batching
        metric = 58.0 - 0.2 * i
      } else {
        // Autocorrelation decay across lag i under buffer size K * 200
        const tau = K * 1.5
        metric = 100.0 * Math.exp(-i / tau)
      }

      yGrid.push(metric)
    }

    let currentMetric = 0
    let computeUtilization = 0
    let effectiveSpeedup = '1.0x'
    let statusLabel = ''

    if (strategy === 'length_bucketing') {
      currentMetric = 55.0 * Math.exp(-0.25 * (K - 1)) + 5.0
      computeUtilization = 100.0 - currentMetric
      const speedup = 1.0 / (1.0 - (58.0 - currentMetric) / 100.0)
      effectiveSpeedup = `${speedup.toFixed(2)}x compute speedup`
      statusLabel = `Padding tokens: ${currentMetric.toFixed(1)}% of total sequence volume`
    } else if (strategy === 'naive_batching') {
      currentMetric = 58.0
      computeUtilization = 42.0
      effectiveSpeedup = '1.00x baseline'
      statusLabel = 'Severe padding waste: 58% of matrix FLOPs spent on zero pad tokens'
    } else {
      currentMetric = 100.0 * Math.exp(-1.0 / (K * 1.5))
      computeUtilization = Math.min(99, 50.0 + K * 3.0)
      effectiveSpeedup = `${(K * 250).toLocaleString()} samples in buffer`
      statusLabel = `Lag-1 autocorrelation: ${(currentMetric / 100).toFixed(2)} (0 = ideal uniform shuffle)`
    }

    return {
      xGrid,
      yGrid,
      currentX: K,
      currentMetric,
      computeUtilization,
      effectiveSpeedup,
      statusLabel,
    }
  }, [strategy, parameterLevel])

  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'overhead metric curve',
              x: results.xGrid,
              y: results.yGrid,
              colour: strategy === 'naive_batching' ? t.tab1 : t.tab0,
              width: 2.5,
            },
          ]),
          points([
            {
              name: 'current configuration',
              x: [results.currentX],
              y: [results.currentMetric],
              colour: strategy === 'naive_batching' ? t.tab1 : t.tab0,
              size: 6,
            },
          ]),
        ],
        {
          figure: fig,
          title:
            strategy === 'shuffle_window'
              ? 'Autocorrelation decay across batch lags'
              : 'Padding waste reduction as length buckets increase',
          x: {
            label: strategy === 'shuffle_window' ? 'batch lag distance' : 'length bucket count $K$',
            limits: [1, 16],
          },
          y: {
            label: strategy === 'shuffle_window' ? 'sample autocorrelation (%)' : 'padding token overhead (%)',
            limits: [0, 65],
          },
        },
      ),
    [results, strategy, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Training loader dynamics: length bucketing, padding waste, and shuffle buffers"
      caption="One field, read according to the selector, with illustrative curves; the marker shows the chosen setting. Length bucketing: the share of padding tokens against the number of length buckets $K$ (blue), falling from 60% with one bucket towards 5%; at the default $K = 8$ it is 15%. Naive batching: padding stays near 58% whatever the field (orange). Shuffle buffer: the autocorrelation between batches against their lag (blue), whose decay rate the field sets."
      controls={
        <>
          <Select
            label="loading optimization regime"
            value={strategy}
            options={STRATEGY_OPTIONS}
            onChange={(v) => set({ strategy: v })}
          />
          <NumberField
            label="bucketing granularity (number of discrete length bins $K$)"
            value={parameterLevel}
            onChange={(v) => set({ parameterLevel: v })}
            min={1}
            max={16}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'optimization state', value: results.statusLabel },
        { label: 'useful compute FLOPs', value: `${results.computeUtilization.toFixed(1)}%` },
        { label: 'throughput impact', value: results.effectiveSpeedup },
      ]}
    >
      <ResponsiveChart aspect={2} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
