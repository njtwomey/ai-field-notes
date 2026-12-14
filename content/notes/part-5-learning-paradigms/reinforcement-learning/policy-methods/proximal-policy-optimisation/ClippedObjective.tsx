import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { linspace, toFlat } from 'omai-engine/tensor'

const R = toFlat(linspace(0, 2, 401))
const clip = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v))
const objective = (r: number, adv: number, eps: number) => Math.min(r * adv, clip(r, 1 - eps, 1 + eps) * adv)

/** PPO's clipped surrogate for one sample as a function of the probability ratio, for a positive and a negative advantage. */
export function ClippedObjective() {
  const tokens = useTokens()
  const { values, set } = useParams({ eps: 0.2, ratio: 1.3 })
  const eps = values.eps

  const curves = useMemo(
    () => ({
      pos: R.map((r) => objective(r, 1, eps)),
      neg: R.map((r) => objective(r, -1, eps)),
      negLine: R.map((r) => -r),
    }),
    [eps],
  )
  const r = values.ratio
  // The gradient with respect to r is A where the unclipped term is the minimum, and 0 where the clipped term is.
  const gradient = (adv: number) => (r * adv <= clip(r, 1 - eps, 1 + eps) * adv ? adv : 0)

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'clipped, $A = +1$', x: R, y: curves.pos, colour: tokens.tab0 },
            { name: 'unclipped $rA$, $A = +1$', x: R, y: R, colour: tokens.tab0, dash: 'dashed' },
            { name: 'clipped, $A = -1$', x: R, y: curves.neg, colour: tokens.tab1 },
            { name: 'unclipped $rA$, $A = -1$', x: R, y: curves.negLine, colour: tokens.tab1, dash: 'dashed' },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'probability ratio $r$', limits: [0, 2] },
          y: { label: 'objective', limits: [-2, 2] },
        },
      ),
    [curves, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The clipped surrogate objective"
      caption="One sample's contribution to PPO's objective, $\min(rA, \mathrm{clip}(r, 1 - \varepsilon, 1 + \varepsilon) A)$, as a function of the probability ratio $r = \pi_\theta(a \mid s) / \pi_{\mathrm{old}}(a \mid s)$. With a positive advantage the objective rises with $r$ only up to $1 + \varepsilon$ and is flat beyond it, so the gradient stops pushing the action's probability up. With a negative advantage it is flat below $1 - \varepsilon$. In the opposite directions the unclipped term is the minimum, so a step that made things worse is always corrected. Drag the vertical line to read the gradient at a ratio."
      controls={
        <>
          <NumberField
            label="clip range $\varepsilon$"
            value={eps}
            onChange={(v) => set({ eps: v })}
            min={0.05}
            max={0.5}
            step={0.01}
          />
          <NumberField label="ratio $r$" value={r} onChange={(v) => set({ ratio: v })} min={0} max={2} step={0.01} />
        </>
      }
      readouts={[
        {
          label: 'objective at $r$ ($A = +1$, $A = -1$)',
          value: `${formatNumber(objective(r, 1, eps))}, ${formatNumber(objective(r, -1, eps))}`,
        },
        { label: 'gradient in $r$ ($A = +1$, $A = -1$)', value: `${gradient(1)}, ${gradient(-1)}` },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 280}
        narrowAspect={1.4}
        build={build}
        overlay={
          <DraggableLine
            colour={tokens.tab2}
            axis="x"
            value={r}
            onChange={(x) => set({ ratio: Number(x.toFixed(2)) })}
            min={0}
            max={2}
            step={0.01}
            label="r"
          />
        }
      />
    </FigureFrame>
  )
}
