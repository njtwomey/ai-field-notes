import { useCallback, useMemo } from 'react'
import { annotations, cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { linspace, toFlat } from 'omai-engine/tensor'
import { corridorStudy } from '../_shared/corridor'

const GAMMA = 0.95
const GRID = toFlat(linspace(0.02, 0.98, 193))
const snap = (v: number) => Number(Math.min(0.95, Math.max(0.05, v)).toFixed(3))

/**
 * One policy update on the short corridor, seen four ways: the true change in return, the importance-weighted
 * surrogate, PPO's clipped surrogate and the penalised lower bound, over every new policy p, with the KL trust region.
 */
export function CorridorSurrogate() {
  const t = useTokens()
  const { values, set } = useParams({ pOld: 0.3, delta: 0.02, eps: 0.2 })
  const { pOld, delta, eps } = values
  const study = useMemo(() => corridorStudy(pOld, GAMMA, eps, delta, GRID), [pOld, delta, eps])

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          annotations({ regions: [{ x: study.trustRegion, label: '$\\mathrm{KL} \\le \\delta$', colour: t.muted }] }),
          lines([
            { name: 'true change in return', x: GRID, y: study.improvement, colour: t.fg, width: 2.5 },
            { name: 'surrogate $L$', x: GRID, y: study.surrogate, colour: t.tab0 },
            { name: 'clipped surrogate', x: GRID, y: study.clipped, colour: t.tab1 },
            { name: '$L - C \\cdot \\mathrm{KL}$ bound', x: GRID, y: study.bound, colour: t.tab2, dash: 'dashed' },
          ]),
          points([{ name: 'TRPO step', x: [study.trpoStep], y: [study.trpoChange], colour: t.tab0, size: 10 }]),
          points([
            {
              name: 'clipped surrogate’s maximum',
              x: [study.clipStep],
              y: [study.clipChange],
              colour: t.tab1,
              size: 10,
            },
          ]),
          points([
            {
              name: 'best policy',
              x: [study.best],
              y: [study.bestChange],
              colour: t.fg,
              symbol: 'diamond',
              size: 12,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'new policy: probability of right, $p$', limits: [0, 1] },
          y: { label: 'change in return from the old policy', limits: [-5, 9] },
        },
      ),
    [study, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Trust regions on the short corridor"
      caption="The short corridor of Sutton and Barto: three cells, −1 per step, and a middle cell that swaps left and right. The policy cannot tell the cells apart, so it is one number, the probability $p$ of moving right ($\gamma = 0.95$). Drag the vertical line to choose the old policy. The thick ink curve is the true change in return $J(\pi_p) - J(\pi_{\mathrm{old}})$; the blue line is the surrogate, which keeps the old policy's state visits and grows without limit; the orange curve is PPO's clipped surrogate; the dashed green curve is the lower bound $L - C \cdot \mathrm{KL}_{\max}$ with Theorem 1's constant $C$, which plunges off the chart within a few thousandths of the old policy. The shaded band is TRPO's trust region $\mathrm{KL}(\pi_{\mathrm{old}} \| \pi_p) \le \delta$. Both the KL-constrained step and the clipped surrogate's maximum stop well short of where the surrogate would go, and both improve the true return."
      controls={
        <>
          <NumberField
            label="old policy $p$"
            value={pOld}
            onChange={(v) => set({ pOld: snap(v) })}
            min={0.05}
            max={0.95}
            step={0.01}
          />
          <NumberField
            label="trust-region radius $\delta$"
            value={delta}
            onChange={(v) => set({ delta: v })}
            min={0.001}
            max={0.5}
            log
            ladder={[0.005, 0.01, 0.02, 0.05, 0.1, 0.2]}
          />
          <NumberField
            label="clip range $\varepsilon$"
            value={eps}
            onChange={(v) => set({ eps: v })}
            min={0.05}
            max={0.5}
            step={0.01}
          />
        </>
      }
      readouts={[
        { label: '$J(\\pi_{\\mathrm{old}})$', value: formatNumber(study.oldReturn) },
        {
          label: 'TRPO step $p$, true change',
          value: `${formatNumber(study.trpoStep)}, ${formatNumber(study.trpoChange)}`,
        },
        {
          label: 'clipped maximum $p$, true change',
          value: `${formatNumber(study.clipStep)}, ${formatNumber(study.clipChange)}`,
        },
        {
          label: 'bound maximum $p$ ($C$)',
          value: `${formatNumber(study.boundStep)} (C = ${formatNumber(study.penalty)})`,
        },
        { label: 'best $p$, true change', value: `${formatNumber(study.best)}, ${formatNumber(study.bestChange)}` },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 300}
        narrowAspect={1.2}
        build={build}
        overlay={
          <DraggableLine
            colour={t.tab3}
            axis="x"
            value={pOld}
            onChange={(x) => set({ pOld: snap(x) })}
            min={0.05}
            max={0.95}
            step={0.005}
            label="old policy $p$"
          />
        }
      />
    </FigureFrame>
  )
}
