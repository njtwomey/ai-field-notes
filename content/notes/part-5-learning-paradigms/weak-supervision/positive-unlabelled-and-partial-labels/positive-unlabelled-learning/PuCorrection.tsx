import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { trapezoid } from 'omai-engine/numerics/quadrature'
import { normalPdf } from 'omai-engine/numerics/special'
import { item, linspace, toFlat } from 'omai-engine/tensor'

const X_RANGE: [number, number] = [-5, 5]
const GRID = toFlat(linspace(-5, 5, 401))

/** First x on the grid where a curve crosses 1/2 from below, or null if it never does. */
function crossing(ys: number[]): number | null {
  for (let i = 1; i < ys.length; i++) if (ys[i - 1] < 0.5 && ys[i] >= 0.5) return GRID[i]
  return null
}

/**
 * Elkan and Noto's correction in one dimension. Positives are N(Δ/2, 1), negatives N(−Δ/2, 1). A fraction c of the
 * positives is labelled at random (SCAR). A classifier of labelled against unlabelled learns g(x) = c·f(x); dividing by
 * c recovers f. The estimate e₁ = E[g(x) | s = 1] equals c only when the classes do not overlap.
 */
export function PuCorrection() {
  const t = useTokens()
  const { values, set } = useParams({ prior: 0.4, c: 0.3, sep: 3 })
  const pi = values.prior
  const cv = values.c
  const d = values.sep

  const r = useMemo(() => {
    const pPos = toFlat(normalPdf(GRID.map((x) => x - d / 2)))
    const pNeg = toFlat(normalPdf(GRID.map((x) => x + d / 2)))
    const f = GRID.map((_, i) => (pi * pPos[i]) / (pi * pPos[i] + (1 - pi) * pNeg[i]))
    const g = f.map((v) => cv * v)
    // e₁ = E[g(x) | s = 1]; under SCAR the labelled points are distributed as the positives.
    const e1 = item(
      trapezoid(
        g.map((v, i) => v * pPos[i]),
        { x: GRID },
      ),
    )
    const corrected = g.map((v) => Math.min(1, v / e1))
    return { f, g, corrected, e1 }
  }, [pi, cv, d])

  const bayes = crossing(r.f)
  const naive = crossing(r.g)
  const fixed = crossing(r.corrected)
  const fmt = (v: number | null) => (v === null ? 'none' : formatNumber(v))

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: '$P(y = 1 \\mid x)$, true', x: GRID, y: r.f, colour: t.tab0 },
            { name: '$g(x) = P(s = 1 \\mid x)$, labelled vs unlabelled', x: GRID, y: r.g, colour: t.tab1 },
            { name: '$g(x) / e_1$, Elkan–Noto estimate', x: GRID, y: r.corrected, colour: t.tab2, dash: 'dashed' },
            { name: 'threshold 1/2', x: [...X_RANGE], y: [0.5, 0.5], colour: t.muted, dash: 'dashed' },
          ]),
        ],
        { figure: fig, x: { label: '$x$', limits: X_RANGE }, y: { label: 'probability', limits: [0, 1.02] } },
      ),
    [t, r],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Correcting a labelled-versus-unlabelled classifier"
      controls={
        <>
          <NumberField
            label="class prior $\pi$"
            value={pi}
            onChange={(v) => set({ prior: v })}
            min={0.1}
            max={0.9}
            step={0.05}
          />
          <NumberField
            label="label frequency $c$"
            value={cv}
            onChange={(v) => set({ c: v })}
            min={0.05}
            max={1}
            step={0.05}
          />
          <NumberField
            label="class separation $\Delta$"
            value={d}
            onChange={(v) => set({ sep: v })}
            min={0.5}
            max={6}
            step={0.25}
          />
        </>
      }
      caption="Positives are $\mathcal{N}(\Delta/2, 1)$ and negatives $\mathcal{N}(-\Delta/2, 1)$, with class prior $\pi$. Only a fraction $c$ of the positives carries a label, chosen at random. A classifier trained to separate labelled from unlabelled points learns $g(x) = c\,P(y = 1 \mid x)$ (orange): the same shape as the true posterior (blue), scaled down by $c$. Thresholding $g$ at one half (grey, dashed) misses most positives, or all of them when $c < 1/2$. Dividing by $c$ restores the posterior. Elkan and Noto estimate $c$ by $e_1$, the average of $g$ over labelled points; $e_1$ equals $c$ only when the classes do not overlap, so with overlap it is too small and the corrected curve (green, dashed) overshoots."
      readouts={[
        { label: '$e_1$ (estimate of $c$)', value: formatNumber(r.e1) },
        { label: 'true boundary', value: fmt(bayes) },
        { label: 'naive boundary, g = 1/2', value: fmt(naive) },
        { label: 'corrected boundary', value: fmt(fixed) },
      ]}
    >
      <ResponsiveChart aspect={720 / 280} build={build} />
    </FigureFrame>
  )
}
