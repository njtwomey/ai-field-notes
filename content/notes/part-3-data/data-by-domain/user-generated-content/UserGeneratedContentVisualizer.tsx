import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'

type AnalysisView = 'queue_volume' | 'dialect_disparity'

const ANALYSIS_VIEW_OPTIONS: { value: AnalysisView; label: string }[] = [
  { value: 'queue_volume', label: 'Moderation Queue Load & Precision (Prevalence = 0.5%)' },
  { value: 'dialect_disparity', label: 'False Flag Disparity (Standard vs Colloquial Dialect)' },
]

export function UserGeneratedContentVisualizer() {
  const tokens = useTokens()
  const { values, set } = useParams({ analysisView: 'queue_volume' as AnalysisView, threshold: 0.5 })

  const results = useMemo(() => {
    // 100,000 daily posts, 0.5% true violation base rate (500 true violations, 99,500 clean)
    // 85% Standard, 15% Colloquial/AAVE
    const tau = values.threshold

    // Sweep across thresholds [0.15 .. 0.85]
    const tauGrid: number[] = []
    const queueVolumeCurve: number[] = []
    const precisionCurve: number[] = []
    const fprStdCurve: number[] = []
    const fprAaveCurve: number[] = []

    for (let t = 0.15; t <= 0.85; t += 0.05) {
      tauGrid.push(t)

      // Recall decays with higher threshold
      const recall = Math.max(0.1, 1.0 - Math.pow(t, 1.6))
      const truePositives = 500 * recall

      // False positive rates
      const fprStd = 0.06 * Math.exp(-3.5 * t)
      const fprAave = 0.15 * Math.exp(-3.2 * t) // 2.5x higher due to dialectal lexical overlap

      const falsePositives = 84575 * fprStd + 14925 * fprAave
      const totalQueue = truePositives + falsePositives
      const precision = totalQueue > 0 ? (truePositives / totalQueue) * 100.0 : 100.0

      queueVolumeCurve.push(totalQueue)
      precisionCurve.push(precision)
      fprStdCurve.push(fprStd * 100.0)
      fprAaveCurve.push(fprAave * 100.0)
    }

    // Current point calculations
    const currentRecall = Math.max(0.1, 1.0 - Math.pow(tau, 1.6))
    const currentTP = 500 * currentRecall
    const curFprStd = 0.06 * Math.exp(-3.5 * tau)
    const curFprAave = 0.15 * Math.exp(-3.2 * tau)
    const curFP = 84575 * curFprStd + 14925 * curFprAave
    const curQueue = currentTP + curFP
    const curPrecision = curQueue > 0 ? (currentTP / curQueue) * 100.0 : 100.0
    const disparityRatio = curFprAave / Math.max(0.0001, curFprStd)

    return {
      tauGrid,
      queueVolumeCurve,
      precisionCurve,
      fprStdCurve,
      fprAaveCurve,
      currentRecall: currentRecall * 100.0,
      curQueue: Math.round(curQueue),
      curPrecision,
      curFprStd: curFprStd * 100.0,
      curFprAave: curFprAave * 100.0,
      disparityRatio,
      currentY: values.analysisView === 'queue_volume' ? Math.round(curQueue) : curFprAave * 100.0,
    }
  }, [values.analysisView, values.threshold])

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          ...(values.analysisView === 'queue_volume'
            ? [
                lines([
                  {
                    name: 'Human Review Queue Backlog',
                    x: results.tauGrid,
                    y: results.queueVolumeCurve,
                    colour: tokens.tab0,
                    width: 2.5,
                  },
                ]),
              ]
            : [
                lines([
                  {
                    name: 'Colloquial / AAVE Dialect FPR',
                    x: results.tauGrid,
                    y: results.fprAaveCurve,
                    colour: tokens.tab2,
                    width: 2.5,
                  },
                  {
                    name: 'Standard English FPR',
                    x: results.tauGrid,
                    y: results.fprStdCurve,
                    colour: tokens.tab0,
                    width: 2,
                    dash: 'dashed',
                  },
                ]),
              ]),
          points([
            { name: 'Operating Point', x: [values.threshold], y: [results.currentY], colour: tokens.tab1, size: 8 },
          ]),
        ],
        {
          figure: fig,
          title: 'Operating Threshold Dynamics',
          x: {
            label: 'Automated Moderation Filter Threshold ($\\tau$)',
            limits: [0.15, 0.85],
          },
          y: {
            label:
              values.analysisView === 'queue_volume' ? 'Daily Queue Volume (Posts/Day)' : 'False Positive Rate (%)',
            limits: values.analysisView === 'queue_volume' ? [0, 4000] : [0, 10],
          },
        },
      ),
    [results, values, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Content Moderation Ingestion: Queue Saturation and Dialectal False Flags"
      caption="In user-generated content, extreme class imbalance (0.5% violation rate) means false positives dominate moderation queues at low thresholds. Furthermore, non-standard dialects and colloquial speech suffer 2.5x higher false-positive rates due to lexical overlap with toxicity keywords."
      controls={
        <>
          <Select
            width="fill"
            label="moderation metric"
            value={values.analysisView}
            onChange={(v) => set({ analysisView: v })}
            options={ANALYSIS_VIEW_OPTIONS}
          />
          <NumberField
            label="automated toxicity classifier operating threshold $\tau$"
            value={values.threshold}
            onChange={(v) => set({ threshold: v })}
            min={0.2}
            max={0.8}
            step={0.05}
          />
        </>
      }
      readouts={[
        { label: 'Violation Recall', value: `${results.currentRecall.toFixed(1)}%` },
        { label: 'Queue Volume', value: `${results.curQueue} posts/day` },
        { label: 'Queue Precision', value: `${results.curPrecision.toFixed(1)}% true violations` },
        { label: 'Dialect Disparity', value: `${results.disparityRatio.toFixed(1)}x higher FPR in colloquial posts` },
      ]}
    >
      <ResponsiveChart aspect={2} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
