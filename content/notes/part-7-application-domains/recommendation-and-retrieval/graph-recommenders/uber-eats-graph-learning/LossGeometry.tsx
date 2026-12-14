import { useCallback } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'

const hinge = (x: number) => Math.max(0, x)
const snap = (v: number) => Math.min(2, Math.max(-2, Number((Math.round(v / 0.01) * 0.01).toFixed(2))))

/**
 * The max-margin loss with low-rank positives for one user with a heavily ordered dish v, a lightly ordered dish l and
 * a never-ordered dish n. Scores s = z_u · z_item. Edge (u, v): hinge(s_n − s_v + γ1) + λ·hinge(s_l − s_v + γ2).
 * Edge (u, l): hinge(s_n − s_l + γ1); it has no lighter positive.
 */
export function LossGeometry() {
  const t = useTokens()
  const { values, set } = useParams({ g1: 1, g2: 0.4, lambda: 0.5, sv: 1.2, sl: 0.9, sn: -0.2 })
  const { g1, g2, lambda, sv, sl, sn } = values

  const negV = hinge(sn - sv + g1)
  const lowV = hinge(sl - sv + g2)
  const negL = hinge(sn - sl + g1)
  const total = negV + lambda * lowV + negL

  // Margin zones drawn as horizontal bars: an item inside a zone is too close to the positive above it.
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ x: [-2.5, 2.5], y: [0.8, 0.8], colour: t.muted, width: 1 }]),
          points([
            { name: 'heavily ordered dish $v$', x: [sv], y: [0.8], colour: t.tab0 },
            { name: 'lightly ordered dish $l$', x: [sl], y: [0.8], colour: t.tab1 },
            { name: 'never-ordered dish $n$', x: [sn], y: [0.8], colour: t.tab2 },
          ]),
          lines([
            { name: 'margin $\\gamma_2$ below $v$ (for $l$)', x: [sv - g2, sv], y: [0.55, 0.55], colour: t.tab1 },
            { name: 'margin $\\gamma_1$ below $v$ (for $n$)', x: [sv - g1, sv], y: [0.4, 0.4], colour: t.tab2 },
            {
              name: 'margin $\\gamma_1$ below $l$ (for $n$)',
              x: [sl - g1, sl],
              y: [0.25, 0.25],
              colour: t.tab2,
              dash: 'dashed',
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'score $s = z_u \\cdot z_{\\mathrm{dish}}$', limits: [-2.5, 2.5] },
          y: { limits: [0, 1] },
        },
      ),
    [sv, sl, sn, g1, g2, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Margins for negatives and low-rank positives"
      controls={
        <>
          <NumberField
            label="negative margin $\gamma_1$"
            value={g1}
            onChange={(v) => set({ g1: v })}
            min={0.1}
            max={2}
            step={0.05}
          />
          <NumberField
            label="low-rank margin $\gamma_2$"
            value={g2}
            onChange={(v) => set({ g2: v })}
            min={0}
            max={2}
            step={0.05}
          />
          <NumberField
            label="low-rank weight $\lambda$"
            value={lambda}
            onChange={(v) => set({ lambda: v })}
            min={0}
            max={2}
            step={0.05}
          />
        </>
      }
      readouts={[
        { label: '$(u, v)$ vs $n$', value: formatNumber(negV) },
        { label: '$\\lambda \\times (u, v)$ vs $l$', value: formatNumber(lambda * lowV) },
        { label: '$(u, l)$ vs $n$', value: formatNumber(negL) },
        { label: 'total loss', value: formatNumber(total) },
      ]}
      caption="Scores of three dishes for one user on a line: a dish ordered often ($v$), a dish ordered rarely ($l$) and a dish never ordered ($n$). Bars show the margin each score must clear: $l$ must sit at least $\gamma_2$ below $v$, and $n$ at least $\gamma_1$ below both $v$ and $l$. Any item inside a bar adds a hinge term. Drag the three scores; with $\gamma_2 < \gamma_1$ the loss is zero only for the order $v > l > n$ with gaps, so heavily ordered dishes rank above lightly ordered ones, which rank above the rest. After Liu et al. (2019)."
    >
      <ResponsiveChart
        aspect={720 / 260}
        narrowAspect={1.4}
        build={build}
        overlay={
          <>
            <DraggableLine
              colour={t.tab3}
              axis="x"
              value={sv}
              onChange={(v) => set({ sv: snap(v) })}
              min={-2}
              max={2}
              step={0.01}
              label="$v$"
            />
            <DraggableLine
              colour={t.tab3}
              axis="x"
              value={sl}
              onChange={(v) => set({ sl: snap(v) })}
              min={-2}
              max={2}
              step={0.01}
              label="$l$"
            />
            <DraggableLine
              colour={t.tab3}
              axis="x"
              value={sn}
              onChange={(v) => set({ sn: snap(v) })}
              min={-2}
              max={2}
              step={0.01}
              label="$n$"
            />
          </>
        }
      />
    </FigureFrame>
  )
}
