import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { expit, logaddexp } from 'omai-engine/numerics/special'
import { item, linspace, toFlat } from 'omai-engine/tensor'

const XS = toFlat(linspace(-4, 4, 300))
/** τ·log(e^{a/τ} + e^{b/τ}), by omai-engine's logaddexp. */
const lse = (a: number, b: number, tau: number) => tau * item(logaddexp(a / tau, b / tau))

/**
 * Two logits, z₁ = x (moved along the axis) and z₂ = 0. Log-sum-exp with temperature τ is a smooth maximum; its
 * derivative in x is the softmax probability of the first logit, a smoothed step.
 */
export function SmoothMax() {
  const tokens = useTokens()
  const { values: state, set } = useParams({ tau: 1, x: 1 })

  const series = useMemo(() => {
    const t = state.tau
    return [
      { name: 'max(x, 0)', x: XS, y: XS.map((v) => Math.max(v, 0)), colour: tokens.tab0, dash: 'dashed' as const },
      {
        name: 'τ · LSE(x/τ, 0)',
        x: XS,
        y: toFlat(
          logaddexp(
            XS.map((v) => v / t),
            0,
          ),
        ).map((v) => t * v),
        colour: tokens.tab1,
      },
      { name: 'softmax p₁ = ∂ LSE / ∂x', x: XS, y: toFlat(expit(XS.map((v) => v / t))), colour: tokens.tab2 },
    ]
  }, [state.tau, tokens])

  const p1 = item(expit(state.x / state.tau))
  const value = lse(state.x, 0, state.tau)

  const build = useCallback(
    (fig: Figure) =>
      cartesian([lines(series)], {
        figure: fig,
        x: { label: 'z₁', limits: [-4, 4] },
        y: { label: 'value', limits: [-0.2, 4.4] },
      }),
    [series],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Log-sum-exp is a smooth maximum"
      caption="Two logits, $z_1 = x$ and $z_2 = 0$. The orange curve is log-sum-exp at temperature $\tau$; it lies above $\max(x, 0)$ by at most $\tau \log 2$, and it approaches the maximum as $\tau$ shrinks. Its slope is the softmax probability of the first logit (green), a smoothed step that sharpens into an indicator as $\tau \to 0$. Drag the line labelled $z_1$ to read the values."
      controls={
        <>
          <NumberField
            label="temperature τ"
            value={state.tau}
            onChange={(v) => set({ tau: v })}
            min={0.05}
            max={3}
            step={0.05}
          />
          <NumberField label="logit z₁" value={state.x} onChange={(v) => set({ x: v })} min={-4} max={4} step={0.05} />
        </>
      }
      readouts={[
        { label: 'max(z₁, 0)', value: formatNumber(Math.max(state.x, 0)) },
        { label: 'τ · LSE', value: formatNumber(value) },
        { label: 'gap (≤ τ log 2)', value: formatNumber(value - Math.max(state.x, 0)) },
        { label: 'softmax (p₁, p₂)', value: `(${formatNumber(p1)}, ${formatNumber(1 - p1)})` },
      ]}
    >
      <ResponsiveChart
        aspect={2.25}
        narrowAspect={1.4}
        build={build}
        overlay={
          <DraggableLine
            colour={tokens.tab3}
            axis="x"
            value={state.x}
            onChange={(v) => set({ x: v })}
            min={-4}
            max={4}
            step={0.05}
            label="z₁"
          />
        }
      />
    </FigureFrame>
  )
}
