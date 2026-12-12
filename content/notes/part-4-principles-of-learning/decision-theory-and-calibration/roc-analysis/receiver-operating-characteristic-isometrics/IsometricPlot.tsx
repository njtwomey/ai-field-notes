import { useCallback } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  chain,
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  onGrid,
  ResponsiveChart,
  Select,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { lineInSquare } from '../../_shared/rocExample'
import type { Point } from '../../_shared/calibration'

type Metric = 'accuracy' | 'precision' | 'f1'
const METRICS: { value: Metric; label: string }[] = [
  { value: 'accuracy', label: 'accuracy' },
  { value: 'precision', label: 'precision' },
  { value: 'f1', label: 'F1' },
]
const LEVELS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
const HANDLE = chain(onGrid(0.001, 0.001), inBox([0.001, 1], [0, 1]))

/** Metric value at (fpr, tpr) for skew ratio c = NEG/POS (Flach 2003, Table 2). */
const value = (metric: Metric, [f, t]: Point, c: number) =>
  metric === 'accuracy'
    ? (t + c * (1 - f)) / (1 + c)
    : metric === 'precision'
      ? t / (t + c * f)
      : (2 * t) / (t + c * f + 1)

/** The isometric of `metric` at level v: a point on it and its slope in ROC space. */
function isometric(metric: Metric, v: number, c: number): { at: Point; slope: number } {
  if (metric === 'accuracy') return { at: [0, v * (1 + c) - c], slope: c }
  if (metric === 'precision') return { at: [0, 0], slope: (v * c) / (1 - v) }
  return { at: [0, v / (2 - v)], slope: (v * c) / (2 - v) }
}

/**
 * ROC isometrics: contour lines of accuracy, precision or F1 in ROC space for a given skew ratio c. Accuracy
 * isometrics are parallel; precision isometrics rotate about the origin; F1 isometrics rotate about (−1/c, 0).
 */
export function IsometricPlot() {
  const { values: state, set } = useParams({ metric: 'accuracy' as Metric, logC: 0, fpr: 0.2, tpr: 0.7 })
  const c = 2 ** state.logC
  const here: Point = [state.fpr, state.tpr]
  const v = value(state.metric, here, c)
  const through = isometric(state.metric, Math.min(Math.max(v, 1e-6), 1 - 1e-6), c)
  const own = lineInSquare(through.at, through.slope)

  // The level isometrics, as one thin curve broken by NaN between segments.
  const levels = LEVELS.flatMap((lv) => {
    const iso = isometric(state.metric, lv, c)
    const seg = lineInSquare(iso.at, iso.slope)
    return seg.x.length === 2 ? [seg] : []
  })
  const segX = levels.flatMap((s) => [s.x[0], s.x[1], Number.NaN])
  const segY = levels.flatMap((s) => [s.y[0], s.y[1], Number.NaN])

  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            ...(own.x.length > 0
              ? [{ name: 'isometric through the point', x: own.x, y: own.y, colour: t.tab0, width: 2 }]
              : []),
            ...(segX.length > 0 ? [{ x: segX, y: segY, colour: t.muted, width: 1, opacity: 0.7 }] : []),
          ]),
          points([{ name: 'classifier', x: [state.fpr], y: [state.tpr], colour: t.fg }]),
          points([
            {
              x: [state.fpr],
              y: [state.tpr],
              symbol: 'none',
              labels: ['classifier'],
              labelOffset: [6, -12],
              labelColour: t.fg,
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
    [own, segX, segY, state.fpr, state.tpr, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="ROC isometrics"
      caption="Thin lines join ROC points with equal metric value, at levels 0.1 to 0.9, for skew ratio c (negatives per positive, times the cost ratio). Accuracy isometrics are parallel with slope c. Precision isometrics all pass through the origin. F1 isometrics all pass through (−1/c, 0), off the chart to the left. Drag the classifier and change c: the slope of its isometric is the trade-off the metric makes at that point."
      controls={
        <>
          <Select label="metric" value={state.metric} options={METRICS} onChange={(m) => set({ metric: m })} />
          <NumberField
            label="log₂ c"
            value={state.logC}
            onChange={(x) => set({ logC: x })}
            min={-3}
            max={3}
            step={0.1}
            slider={false}
          />
        </>
      }
      readouts={[
        { label: 'c', value: formatNumber(c) },
        { label: state.metric, value: formatNumber(v) },
        { label: 'effective skew (slope)', value: formatNumber(through.slope) },
      ]}
    >
      <div className="mx-auto w-full max-w-md">
        <ResponsiveChart
          square
          build={build}
          overlay={
            <DraggablePoints
              points={[here]}
              constrain={HANDLE}
              colour={t.fg}
              labels={['classifier']}
              onChange={(pts) => {
                const p = pts[0]
                if (p) set({ fpr: p[0], tpr: p[1] })
              }}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
