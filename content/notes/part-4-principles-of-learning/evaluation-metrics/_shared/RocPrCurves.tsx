import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggablePoints, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { averagePrecision, binormalAuc, binormalEer, curves, nearestIndex, rates } from './binormal'

const clampT = (t: number) => Math.min(8, Math.max(-4, t))

/**
 * ROC and precision-recall curves of the binormal model side by side. Prevalence changes the PR curve and leaves the
 * ROC curve alone; the operating point is dragged along the ROC curve and shown on both.
 */
export function RocPrCurves({
  title = 'ROC and precision-recall curves',
  caption,
  prevalence = 0.1,
  separation = 1.5,
  showEer = false,
}: {
  title?: string
  caption?: string
  prevalence?: number
  separation?: number
  showEer?: boolean
}) {
  const tk = useTokens()
  const { values, set } = useParams({ pi: prevalence, d: separation, t: separation / 2 })
  const { pi, d, t } = values

  const c = useMemo(() => curves(d, pi), [d, pi])
  const ap = useMemo(() => averagePrecision(d, pi), [d, pi])
  const at = rates(t, d)
  const precisionAt = (pi * at.tpr) / (pi * at.tpr + (1 - pi) * at.fpr || 1)
  const eer = binormalEer(d)

  const buildRoc = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'chance', x: [0, 1], y: [0, 1], colour: tk.muted, dash: 'dashed', width: 1, opacity: 0.7 },
            { name: 'ROC curve', x: c.fpr, y: c.tpr, colour: tk.tab0, width: 2 },
            ...(showEer
              ? [{ name: 'FPR = FNR', x: [0, 1], y: [1, 0], colour: tk.tab2, dash: 'dashed' as const, width: 2 }]
              : []),
          ]),
          ...(showEer ? [points([{ name: 'equal error rate', x: [eer], y: [1 - eer], colour: tk.tab2 }])] : []),
          points([{ x: [at.fpr], y: [at.tpr], labels: ['operating point'], symbol: 'none', labelOffset: [8, 10] }]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: 'false-positive rate', limits: [0, 1] },
          y: { label: 'true-positive rate', limits: [0, 1] },
        },
      ),
    [c, showEer, eer, at.fpr, at.tpr, tk],
  )

  const buildPr = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'chance (precision = π)',
              x: [0, 1],
              y: [pi, pi],
              colour: tk.muted,
              dash: 'dashed',
              width: 1,
              opacity: 0.7,
            },
            { name: 'PR curve', x: c.tpr, y: c.precision, colour: tk.tab1, width: 2 },
          ]),
          points([{ name: 'operating point', x: [at.tpr], y: [precisionAt], colour: tk.fg }]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: 'recall', limits: [0, 1] },
          y: { label: 'precision', limits: [0, 1] },
        },
      ),
    [c, pi, at.tpr, precisionAt, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title={title}
      caption={
        caption ??
        'Scores are N(0, 1) for negatives and N(d, 1) for positives. Left: the ROC curve, true-positive rate against false-positive rate over all thresholds. Right: precision against recall. Drag the operating point along the ROC curve to move the threshold. Lower the prevalence: the ROC curve and AUROC do not move, while precision and average precision fall.'
      }
      controls={
        <>
          <NumberField
            label="prevalence π"
            value={pi}
            onChange={(v) => set({ pi: v })}
            min={0.01}
            max={0.5}
            step={0.01}
          />
          <NumberField
            label="separation d"
            value={d}
            onChange={(v) => set({ d: v })}
            min={0}
            max={4}
            step={0.1}
            slider={false}
          />
          <NumberField label="threshold t" value={t} onChange={(v) => set({ t: v })} min={-4} max={8} step={0.01} />
        </>
      }
      readouts={[
        { label: 'AUROC', value: formatNumber(binormalAuc(d)) },
        { label: 'average precision', value: formatNumber(ap) },
        { label: 'TPR', value: formatNumber(at.tpr) },
        { label: 'FPR', value: formatNumber(at.fpr) },
        { label: 'precision', value: formatNumber(precisionAt) },
        ...(showEer ? [{ label: 'EER', value: formatNumber(eer) }] : []),
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          square
          build={buildRoc}
          overlay={
            <DraggablePoints
              points={[[at.fpr, at.tpr]]}
              onChange={(pts) => {
                const p = pts[0]
                if (p) set({ t: clampT(c.thresholds[nearestIndex(c.fpr, c.tpr, [p[0], p[1]])]) })
              }}
              colour={tk.fg}
              labels={['operating point']}
            />
          }
        />
        <ResponsiveChart className="min-w-0" square build={buildPr} />
      </div>
    </FigureFrame>
  )
}
