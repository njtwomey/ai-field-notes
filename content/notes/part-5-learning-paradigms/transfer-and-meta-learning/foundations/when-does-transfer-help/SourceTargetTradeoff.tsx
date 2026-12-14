import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { linspace, toFlat } from 'omai-engine/tensor'

const ALPHA = toFlat(linspace(0, 1, 201))
const snap = (v: number) => Math.min(1, Math.max(0, Number((Math.round(v / 0.005) * 0.005).toFixed(3))))

/**
 * Estimating a target mean from n_t target and n_s source observations whose mean is off by δ. The combined estimate
 * α x̄_s + (1 − α) x̄_t has MSE α²(δ² + σ²/n_s) + (1 − α)² σ²/n_t; everything is shown relative to target only (α = 0).
 */
export function SourceTargetTradeoff() {
  const t = useTokens()
  const { values, set } = useParams({ delta: 0.3, nt: 10, ns: 500, alpha: 0.5 })
  const { delta, nt, ns, alpha } = values

  const r = useMemo(() => {
    const vt = 1 / nt
    const vs = 1 / ns
    const rel = (a: number) => (a * a * (delta * delta + vs) + (1 - a) * (1 - a) * vt) / vt
    const star = vt / (delta * delta + vs + vt)
    const pooled = ns / (ns + nt)
    return { curve: ALPHA.map(rel), star, pooled, rel }
  }, [delta, nt, ns])

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'combined estimate', x: ALPHA, y: r.curve, colour: t.tab0, width: 2 },
            { name: 'target only', x: [0, 1], y: [1, 1], colour: t.muted, width: 1, opacity: 0.7, dash: 'dashed' },
          ]),
          points([
            { name: 'source only', x: [1], y: [r.rel(1)], colour: t.tab1, size: 9 },
            {
              name: 'pooled, $\\alpha = n_s/(n_s + n_t)$',
              x: [r.pooled],
              y: [r.rel(r.pooled)],
              colour: t.tab2,
              size: 9,
            },
            { name: 'optimum $\\alpha^*$', x: [r.star], y: [r.rel(r.star)], colour: t.fg, symbol: 'diamond', size: 12 },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'weight on source $\\alpha$', limits: [0, 1] },
          y: { label: 'MSE relative to target only', limits: [0, 3] },
        },
      ),
    [r, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Borrowing from a biased source"
      caption="Mean squared error of $\alpha \cdot$ (source mean) $+ (1 - \alpha) \cdot$ (target mean) (blue), relative to using the target alone, for unit noise variance. The orange dot is the source alone, the green dot pooling the two samples, and the ink diamond the optimum $\alpha^*$. Drag the vertical line or use the $\alpha$ slider. Below the dashed grey line the source helps; above it the source hurts (the axis stops at 3). Every $\alpha$ between 0 and $2\alpha^*$ helps, and pooling the two samples hurts once the bias $\delta$ is large compared with the target's standard error."
      controls={
        <>
          <NumberField
            label="bias $\delta / \sigma$"
            value={delta}
            onChange={(v) => set({ delta: v })}
            min={0}
            max={1.5}
            step={0.01}
          />
          <NumberField
            label="target sample size $n_t$"
            value={nt}
            onChange={(v) => set({ nt: v })}
            min={1}
            max={100}
            step={1}
            integer
          />
          <NumberField
            label="source sample size $n_s$"
            value={ns}
            onChange={(v) => set({ ns: v })}
            min={10}
            max={2000}
            step={10}
            integer
          />
          <NumberField
            label="weight on source $\alpha$"
            value={alpha}
            onChange={(v) => set({ alpha: v })}
            min={0}
            max={1}
            step={0.005}
          />
        </>
      }
      readouts={[
        { label: 'relative MSE at $\\alpha$', value: formatNumber(r.rel(alpha)) },
        { label: 'optimal $\\alpha^*$', value: formatNumber(r.star) },
        { label: 'break-even $2\\alpha^*$', value: formatNumber(Math.min(2 * r.star, 1)) },
        { label: 'relative MSE, pooled', value: formatNumber(r.rel(r.pooled)) },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 280}
        narrowAspect={1.4}
        build={build}
        overlay={
          <DraggableLine
            colour={t.tab3}
            axis="x"
            value={alpha}
            onChange={(v) => set({ alpha: snap(v) })}
            min={0}
            max={1}
            step={0.005}
            label="$\alpha$"
          />
        }
      />
    </FigureFrame>
  )
}
