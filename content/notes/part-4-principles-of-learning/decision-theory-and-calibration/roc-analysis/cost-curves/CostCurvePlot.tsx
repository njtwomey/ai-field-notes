import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { trapezoid } from 'omai-engine/numerics/quadrature'
import { item, linspace, toFlat } from 'omai-engine/tensor'
import { rocExample } from '../../_shared/rocExample'

const PC = toFlat(linspace(0, 1, 201))

/**
 * Drummond and Holte's cost curves for the thresholds of one scoring classifier. Each ROC point (FPR, TPR) becomes the
 * line NE = FNR·PC + FPR·(1 − PC) from (0, FPR) to (1, FNR). The lower envelope of the lines is the classifier's cost
 * curve, and corresponds to the ROC convex hull.
 */
export function CostCurvePlot() {
  const { values, set } = useParams({ pc: 0.5 })
  const pc = values.pc
  const data = useMemo(() => rocExample(), [])

  const ops = useMemo(() => data.curve.map(([fpr, tpr]) => ({ fpr, fnr: 1 - tpr })), [data])
  // One thin line per threshold, joined into one curve with NaN breaks.
  const segments = useMemo(
    () => ({ x: ops.flatMap(() => [0, 1, Number.NaN]), y: ops.flatMap((l) => [l.fpr, l.fnr, Number.NaN]) }),
    [ops],
  )
  const envelope = useMemo(() => PC.map((x) => Math.min(...ops.map((l) => l.fnr * x + l.fpr * (1 - x)))), [ops])
  const auc = useMemo(() => item(trapezoid(envelope, { x: PC })), [envelope])

  const best = ops.reduce((a, b) => (b.fnr * pc + b.fpr * (1 - pc) < a.fnr * pc + a.fpr * (1 - pc) ? b : a))
  const cost = best.fnr * pc + best.fpr * (1 - pc)

  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'always negative', x: [0, 1], y: [0, 1], colour: t.muted, width: 1, opacity: 0.7, dash: 'dashed' },
            { name: 'always positive', x: [0, 1], y: [1, 0], colour: t.muted, width: 1, opacity: 0.7, dash: 'dashed' },
            { name: 'best threshold here', x: [0, 1], y: [best.fpr, best.fnr], colour: t.tab1, width: 2 },
            { name: 'lower envelope', x: PC, y: envelope, colour: t.fg, width: 2 },
            { x: segments.x, y: segments.y, colour: t.muted, width: 1, opacity: 0.7 },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'probability cost $\\mathrm{PC}(+)$', limits: [0, 1] },
          y: { label: 'normalised expected cost', limits: [0, 1] },
        },
      ),
    [best, envelope, segments, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Cost curves of one scoring classifier"
      caption="Each thin line is one threshold of the classifier from the ROC convex hull figure: its normalised expected cost as the probability cost $\mathrm{PC}(+)$ runs from 0 to 1. The ink line is their lower envelope, the best achievable cost at each operating point; it is the dual of the ROC convex hull. The dashed lines are the trivial classifiers. Drag the vertical line to an operating point to read off the best threshold (orange) and its cost."
      controls={
        <NumberField
          label="probability cost $\mathrm{PC}(+)$"
          value={pc}
          onChange={(v) => set({ pc: v })}
          min={0}
          max={1}
          step={0.005}
        />
      }
      readouts={[
        { label: 'best threshold (FPR, TPR)', value: `(${formatNumber(best.fpr)}, ${formatNumber(1 - best.fnr)})` },
        { label: 'normalised expected cost', value: formatNumber(cost) },
        { label: 'trivial classifier', value: formatNumber(Math.min(pc, 1 - pc)) },
        { label: 'area under the envelope', value: formatNumber(auc) },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 340}
        narrowAspect={1.4}
        build={build}
        overlay={
          <DraggableLine
            colour={t.tab0}
            axis="x"
            value={pc}
            onChange={(v) => set({ pc: v })}
            min={0}
            max={1}
            step={0.005}
            label="operating point $\mathrm{PC}(+)$"
          />
        }
      />
    </FigureFrame>
  )
}
