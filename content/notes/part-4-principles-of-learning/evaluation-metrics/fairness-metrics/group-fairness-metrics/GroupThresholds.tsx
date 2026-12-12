import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggablePoints, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { curves, expectedCounts, metricsFrom, nearestIndex } from '../../_shared/binormal'

const clampT = (t: number) => Math.min(5, Math.max(-3, t))

/**
 * Two groups scored by the same kind of classifier, each with its own base rate and separation, and each with its own
 * threshold. The ROC plot shows both groups' curves and operating points; the readouts show the group-fairness gaps.
 */
export function GroupThresholds() {
  const tk = useTokens()
  const { values, set } = useParams({ baseA: 0.4, baseB: 0.2, dA: 2, dB: 1.5, tA: 1, tB: 1 })
  const { baseA, baseB, dA, dB, tA, tB } = values

  const cA = useMemo(() => curves(dA, baseA), [dA, baseA])
  const cB = useMemo(() => curves(dB, baseB), [dB, baseB])
  const mA = metricsFrom(expectedCounts(tA, dA, baseA, 1000))
  const mB = metricsFrom(expectedCounts(tB, dB, baseB, 1000))
  // Each operating point is a location on its own group's ROC curve; dragging it along the curve sets that threshold.
  const gap = (a: number, b: number) => formatNumber(Math.abs(a - b))

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'chance', x: [0, 1], y: [0, 1], colour: tk.muted, dash: 'dashed', width: 1, opacity: 0.7 },
            { name: 'group A', x: cA.fpr, y: cA.tpr, colour: tk.tab0, width: 2 },
            { name: 'group B', x: cB.fpr, y: cB.tpr, colour: tk.tab1, width: 2 },
          ]),
          points([
            {
              x: [mA.fpr, mB.fpr],
              y: [mA.recall, mB.recall],
              labels: ['group A', 'group B'],
              symbol: 'none',
              labelOffset: [8, 10],
            },
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: 'false-positive rate', limits: [0, 1] },
          y: { label: 'true-positive rate', limits: [0, 1] },
        },
      ),
    [cA, cB, mA.fpr, mA.recall, mB.fpr, mB.recall, tk],
  )

  const field = (label: string, value: number, onChange: (v: number) => void) => (
    <NumberField label={label} value={value} onChange={onChange} min={0.05} max={0.7} step={0.01} slider={false} />
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="One classifier, two groups"
      caption="Each group has its own base rate and its own score separation, and each gets its own threshold (drag the operating points along the ROC curves). Demographic parity asks for equal positive-prediction rates, equal opportunity for equal true-positive rates, equalised odds for equal true- and false-positive rates, and predictive parity for equal precision. With different base rates, try to make every gap zero at once: you cannot, unless the classifier is perfect."
      controls={
        <>
          {field('base rate, group A', baseA, (v) => set({ baseA: v }))}
          {field('base rate, group B', baseB, (v) => set({ baseB: v }))}
          <NumberField
            label="separation, group A"
            value={dA}
            onChange={(v) => set({ dA: v })}
            min={0.5}
            max={3.5}
            step={0.1}
            slider={false}
          />
          <NumberField
            label="separation, group B"
            value={dB}
            onChange={(v) => set({ dB: v })}
            min={0.5}
            max={3.5}
            step={0.1}
            slider={false}
          />
          <NumberField
            label="threshold, group A"
            value={tA}
            onChange={(v) => set({ tA: v })}
            min={-3}
            max={5}
            step={0.01}
          />
          <NumberField
            label="threshold, group B"
            value={tB}
            onChange={(v) => set({ tB: v })}
            min={-3}
            max={5}
            step={0.01}
          />
        </>
      }
      readouts={[
        {
          label: 'positive rate A / B',
          value: `${formatNumber(mA.selectionRate)} / ${formatNumber(mB.selectionRate)}`,
        },
        { label: 'demographic parity gap', value: gap(mA.selectionRate, mB.selectionRate) },
        { label: 'TPR gap (equal opportunity)', value: gap(mA.recall, mB.recall) },
        { label: 'FPR gap', value: gap(mA.fpr, mB.fpr) },
        { label: 'precision gap (predictive parity)', value: gap(mA.precision, mB.precision) },
      ]}
    >
      <div className="mx-auto w-full max-w-xl">
        <ResponsiveChart
          square
          build={build}
          overlay={
            <>
              <DraggablePoints
                points={[[mA.fpr, mA.recall]]}
                onChange={(pts) => {
                  const p = pts[0]
                  if (p) set({ tA: clampT(cA.thresholds[nearestIndex(cA.fpr, cA.tpr, [p[0], p[1]])]) })
                }}
                colour={tk.tab0}
                labels={['group A']}
              />
              <DraggablePoints
                points={[[mB.fpr, mB.recall]]}
                onChange={(pts) => {
                  const p = pts[0]
                  if (p) set({ tB: clampT(cB.thresholds[nearestIndex(cB.fpr, cB.tpr, [p[0], p[1]])]) })
                }}
                colour={tk.tab1}
                labels={['group B']}
              />
            </>
          }
        />
      </div>
    </FigureFrame>
  )
}
