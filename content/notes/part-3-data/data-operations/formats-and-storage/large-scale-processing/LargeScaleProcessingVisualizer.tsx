import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'

type ProcessingParadigm = 'count_min_sketch' | 'join_skew' | 'out_of_core'

const PROCESSING_PARADIGM_OPTIONS: { value: ProcessingParadigm; label: string }[] = [
  {
    value: 'count_min_sketch',
    label: 'Count-Min Sketch (Sub-linear memory frequency estimation: Cormode & Muthukrishnan 2005)',
  },
  { value: 'join_skew', label: 'Join Key Skew & Stragglers (Zipfian power-law key distribution)' },
  { value: 'out_of_core', label: 'Out-of-Core Memory Streaming (Chunked disk spilling vs RAM bound)' },
]

export function LargeScaleProcessingVisualizer() {
  const { values, set } = useParams({
    processingParadigm: 'count_min_sketch' as ProcessingParadigm,
    scaleParameter: 500,
  })
  const { processingParadigm, scaleParameter } = values

  const results = useMemo(() => {
    // Generate trade-off curves across parameter W in [100, 2000]
    const wGrid: number[] = []
    const yGrid: number[] = []

    for (let w = 100; w <= 2000; w += 100) {
      wGrid.push(w)
      let metric = 0

      if (processingParadigm === 'count_min_sketch') {
        // Point query overestimation error epsilon = e / w * 100%
        metric = (Math.E / w) * 100.0
      } else if (processingParadigm === 'join_skew') {
        // Maximum partition straggler runtime under skewed distribution (seconds)
        metric = 15.0 + 350.0 / Math.pow(w / 100, 0.4)
      } else {
        // Peak resident set size RAM footprint (MB)
        metric = 32.0 + (w / 2000) * 180.0
      }

      yGrid.push(metric)
    }

    const currentW = scaleParameter
    let currentMetric = 0
    let memoryFootprint = ''
    let operationalStatus = ''

    if (processingParadigm === 'count_min_sketch') {
      currentMetric = (Math.E / currentW) * 100.0
      const depth = 5
      const ramBytes = currentW * depth * 4
      memoryFootprint = `${(ramBytes / 1024).toFixed(1)} KB (vs 8.0 GB exact hash map)`
      operationalStatus = `Frequency error bound: ε = ${(currentMetric / 100).toFixed(4)} with 99.3% confidence`
    } else if (processingParadigm === 'join_skew') {
      currentMetric = 15.0 + 350.0 / Math.pow(currentW / 100, 0.4)
      memoryFootprint = `${currentW} distributed partitions`
      operationalStatus = `Longest straggler partition: ${currentMetric.toFixed(0)}s (bottlenecked by top join key)`
    } else {
      currentMetric = 32.0 + (currentW / 2000) * 180.0
      memoryFootprint = `${currentMetric.toFixed(0)} MB resident memory`
      operationalStatus = `Stable execution: 100% immune to out-of-core OOM crashes`
    }

    return {
      wGrid,
      yGrid,
      currentW,
      currentMetric,
      memoryFootprint,
      operationalStatus,
    }
  }, [processingParadigm, scaleParameter])

  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'system performance curve', x: results.wGrid, y: results.yGrid, colour: t.tab0, width: 2.5 }]),
          points([
            {
              name: 'current scale configuration',
              x: [results.currentW],
              y: [results.currentMetric],
              colour: t.fg,
              symbol: 'diamond',
              size: 10,
            },
          ]),
        ],
        {
          figure: fig,
          title: 'Algorithm performance vs configuration scale',
          x: {
            label:
              processingParadigm === 'count_min_sketch'
                ? 'sketch width table columns $w$'
                : processingParadigm === 'join_skew'
                  ? 'distributed partitions'
                  : 'buffer scale',
            limits: [100, 2000],
          },
          y: {
            label:
              processingParadigm === 'count_min_sketch'
                ? 'point query error bound $\\varepsilon$ (%)'
                : processingParadigm === 'join_skew'
                  ? 'slowest partition runtime (s)'
                  : 'resident memory (MB)',
            // Fitted to the curve of the chosen view, so no view is clipped or squashed
            limits: [0, 1.08 * Math.max(...results.yGrid)],
          },
        },
      ),
    [results, processingParadigm, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Large-scale data processing: sketches, distributed skew, and out-of-core pipelines"
      caption="One curve per challenge, chosen with the selector, against a shared scale field, from illustrative formulas; the ink diamond shows the chosen scale. Count-Min sketch: the error bound $\varepsilon = e / w$ of a point query, as a percentage, falls as the sketch width $w$ grows, while the sketch holds only $5w$ counters. Join skew: the runtime of the slowest partition falls only slowly as partitions are added, because the most frequent join key stays in one partition. Out-of-core streaming: the resident memory of the buffer grows linearly with the buffer scale."
      controls={
        <>
          <Select
            label="large-scale computational challenge"
            value={processingParadigm}
            options={PROCESSING_PARADIGM_OPTIONS}
            onChange={(v) => set({ processingParadigm: v })}
          />
          <NumberField
            label="configuration scale (sketch width $w$ / partition count)"
            value={scaleParameter}
            onChange={(v) => set({ scaleParameter: v })}
            min={100}
            max={2000}
            step={100}
            integer
          />
        </>
      }
      readouts={[
        { label: 'memory footprint', value: results.memoryFootprint },
        { label: 'operational metric', value: `${results.currentMetric.toFixed(2)}` },
        { label: 'runtime status', value: results.operationalStatus },
      ]}
    >
      <ResponsiveChart aspect={2} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
