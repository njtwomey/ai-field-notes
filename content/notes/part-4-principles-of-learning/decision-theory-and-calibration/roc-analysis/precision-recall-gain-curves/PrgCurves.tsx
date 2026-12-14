import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { linspace, toFlat } from 'omai-engine/tensor'
import { rocExample } from '../../_shared/rocExample'

/**
 * The same classifier in precision-recall space and in precision-recall-gain space, at a chosen prevalence π. The
 * rates come from the shared ROC example; precision is recomputed for π. The F1-optimal point and the F1 isometric
 * through it are drawn in both: a hyperbola in PR space, a straight line of slope −1 in PRG space.
 */
export function PrgCurves() {
  const { values: state, set } = useParams({ pi: 0.2 })
  const data = useMemo(() => rocExample(), [])

  const r = useMemo(() => {
    const p = state.pi
    const pts = data.curve
      .filter(([, tpr]) => tpr > 0)
      .map(([fpr, tpr]) => {
        const prec = (p * tpr) / (p * tpr + (1 - p) * fpr)
        const f1 = (2 * prec * tpr) / (prec + tpr)
        return {
          rec: tpr,
          prec,
          f1,
          recG: (tpr - p) / ((1 - p) * tpr),
          precG: (prec - p) / ((1 - p) * prec),
        }
      })
    const best = pts.reduce((a, b) => (b.f1 > a.f1 ? b : a))
    const inGain = pts.filter((q) => q.recG >= 0 && q.precG >= 0)
    const fg = (best.f1 - p) / ((1 - p) * best.f1)
    // F1 isometric in PR space: P = F R / (2R − F), for R > F/2.
    const rs = toFlat(linspace(best.f1 / 2 + 1e-3, 1, 120))
    const iso = { x: rs, y: rs.map((x) => (best.f1 * x) / (2 * x - best.f1)) }
    return { pts, best, inGain, fg, iso }
  }, [data, state.pi])

  const t = useTokens()
  const buildPr = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'baseline precision $= \\pi$',
              x: [0, 1],
              y: [state.pi, state.pi],
              colour: t.muted,
              width: 1,
              opacity: 0.7,
              dash: 'dashed',
            },
            { name: 'PR curve', x: r.pts.map((q) => q.rec), y: r.pts.map((q) => q.prec), colour: t.tab0, width: 2 },
            { name: 'F1 isometric', x: r.iso.x, y: r.iso.y, colour: t.tab1, width: 2, dash: 'dashed' },
          ]),
          points([{ name: 'best F1', x: [r.best.rec], y: [r.best.prec], colour: t.fg }]),
        ],
        { figure: fig, x: { label: 'recall', limits: [0, 1] }, y: { label: 'precision', limits: [0, 1] } },
      ),
    [r, state.pi, t],
  )
  const buildPrg = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'baseline F1 $= \\pi$',
              x: [0, 1],
              y: [1, 0],
              colour: t.muted,
              width: 1,
              opacity: 0.7,
              dash: 'dashed',
            },
            {
              name: 'PRG curve',
              x: r.inGain.map((q) => q.recG),
              y: r.inGain.map((q) => q.precG),
              colour: t.tab0,
              width: 2,
            },
            {
              name: 'F1 isometric',
              x: [Math.max(0, 2 * r.fg - 1), Math.min(1, 2 * r.fg)],
              y: [Math.min(1, 2 * r.fg - Math.max(0, 2 * r.fg - 1)), 2 * r.fg - Math.min(1, 2 * r.fg)],
              colour: t.tab1,
              width: 2,
              dash: 'dashed',
            },
          ]),
          points([{ name: 'best F1', x: [r.best.recG], y: [r.best.precG], colour: t.fg }]),
        ],
        {
          figure: fig,
          x: { label: 'recall gain', limits: [0, 1] },
          y: { label: 'precision gain', limits: [0, 1] },
        },
      ),
    [r, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Precision-recall and precision-recall-gain curves"
      caption="One classifier's thresholds, drawn in PR space (left) and PRG space (right) at prevalence $\pi$. The ink point has the highest F1. The orange dashed line through it is its F1 isometric: a hyperbola in PR space, but in PRG space a straight line of slope −1, so the F1-optimal point is where a line of slope −1 touches the curve. Change $\pi$: the PR baseline (precision $= \pi$) moves, while in PRG space the always-positive classifier stays at (1, 0)."
      controls={
        <NumberField
          label="prevalence $\pi$"
          value={state.pi}
          onChange={(v) => set({ pi: v })}
          min={0.02}
          max={0.8}
          step={0.01}
        />
      }
      readouts={[
        { label: 'best F1', value: formatNumber(r.best.f1) },
        { label: 'its F1 gain', value: formatNumber(r.fg) },
        { label: '(recall gain + precision gain) / 2', value: formatNumber((r.best.recG + r.best.precG) / 2) },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={720 / 300} narrowAspect={350 / 300} build={buildPr} />
        <ResponsiveChart className="min-w-0" aspect={720 / 300} narrowAspect={350 / 300} build={buildPrg} />
      </div>
    </FigureFrame>
  )
}
