import { useCallback } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { ndtr, ndtri } from 'omai-engine/numerics/special'
import { item } from 'omai-engine/tensor'

type Lift = 'value' | 'rate'

const MU = 3.5
const LIFT = 0.05
const X_MAX = 30
const Y_MAX = 1.6
const LIFTS: { value: Lift; label: string }[] = [
  { value: 'value', label: 'purchase values +5%' },
  { value: 'rate', label: 'purchase rate +5%' },
]

/** E[min(R, c)^k] for R ~ LogNormal(mu, s²). */
function cappedMoment(c: number, mu: number, s: number, k: number): number {
  if (!Number.isFinite(c)) return Math.exp(k * mu + (k * k * s * s) / 2)
  const z = (Math.log(c) - mu) / s
  return Math.exp(k * mu + (k * k * s * s) / 2) * item(ndtr(z - k * s)) + c ** k * (1 - item(ndtr(z)))
}

/**
 * Revenue per user Y = B·R with B ~ Bern(p) and R ~ LogNormal(μ, σ²). Capping Y at c lowers the variance and also the
 * treatment effect. Users needed for fixed power scale as variance / effect², so the ratio to the uncapped metric is
 * (var_c / var) / (Δ_c / Δ)². Every ratio is independent of μ, which only sets the currency scale.
 */
function tradeoff(share: number, p: number, s: number, lift: Lift) {
  const c = share <= 0 ? Infinity : Math.exp(MU + s * item(ndtri(1 - share)))
  const m1 = cappedMoment(c, MU, s, 1)
  const m2 = cappedMoment(c, MU, s, 2)
  const mean = p * m1
  const variance = p * m2 - mean * mean
  const full = Math.exp(MU + (s * s) / 2)
  const fullVariance = p * Math.exp(2 * MU + 2 * s * s) - (p * full) ** 2
  const fullEffect = LIFT * p * full
  const effect = lift === 'rate' ? LIFT * p * m1 : p * (cappedMoment(c, MU + Math.log(1 + LIFT), s, 1) - m1)
  const retained = effect / fullEffect
  const varianceRatio = variance / fullVariance
  return { c, varianceRatio, retained, users: varianceRatio / (retained * retained) }
}

export function CappingTradeoff() {
  const tk = useTokens()
  const { values: state, set } = useParams({ share: 2, p: 0.05, sigma: 1.2, lift: 'value' as Lift })

  const build = useCallback(
    (fig: Figure) => {
      const xs = Array.from({ length: X_MAX * 4 + 1 }, (_, i) => i / 4)
      const rows = xs.map((x) => tradeoff(x / 100, state.p, state.sigma, state.lift))
      return cartesian(
        [
          lines([
            { name: 'users needed', x: xs, y: rows.map((r) => Math.min(r.users, Y_MAX)), colour: tk.tab0, width: 2 },
            { name: 'variance', x: xs, y: rows.map((r) => r.varianceRatio), colour: tk.tab1, width: 2 },
            { name: 'effect retained', x: xs, y: rows.map((r) => r.retained), colour: tk.tab2, width: 2 },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'buyers above the cap (%)', limits: [0, X_MAX] },
          y: { label: 'ratio to the uncapped metric', limits: [0, Y_MAX] },
        },
      )
    },
    [state.p, state.sigma, state.lift, tk],
  )

  const r = tradeoff(state.share / 100, state.p, state.sigma, state.lift)

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="What capping revenue buys and costs"
      caption="Revenue per user is zero for non-buyers and log-normal for buyers. Capping each user's revenue at $c$ cuts the variance, but a change in the capped mean is smaller than the change in the true mean. The users needed for fixed power scale as $\text{variance} / \text{effect}^2$, shown relative to no cap (1 = no gain; below 1 = capping helps). When the treatment raises purchase values, much of the effect sits in the tail that the cap removes; when it raises the purchase rate, the capped metric keeps most of it. Drag the line labelled cap, or use its slider; 0% means no cap."
      controls={
        <>
          <NumberField
            label="buyers above the cap (%)"
            value={state.share}
            onChange={(v) => set({ share: v })}
            min={0}
            max={X_MAX}
            step={0.25}
          />
          <NumberField
            label="purchase rate $p$"
            value={state.p}
            onChange={(v) => set({ p: v })}
            min={0.01}
            max={0.3}
            step={0.01}
          />
          <NumberField
            label="log-normal $\sigma$ of purchase value"
            value={state.sigma}
            onChange={(v) => set({ sigma: v })}
            min={0.4}
            max={2}
            step={0.05}
          />
          <Select label="the treatment raises" value={state.lift} options={LIFTS} onChange={(v) => set({ lift: v })} />
        </>
      }
      readouts={[
        { label: 'cap (median purchase = 33.1)', value: Number.isFinite(r.c) ? formatNumber(r.c) : 'none' },
        { label: 'variance ratio', value: formatNumber(r.varianceRatio) },
        { label: 'effect retained', value: formatNumber(r.retained) },
        { label: 'users needed, ratio', value: formatNumber(r.users) },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 320}
        narrowAspect={1.2}
        build={build}
        overlay={
          <DraggableLine
            colour={tk.tab3}
            axis="x"
            value={state.share}
            onChange={(x) => set({ share: Math.round(x * 4) / 4 })}
            min={0}
            max={X_MAX}
            step={0.25}
            label="cap"
          />
        }
      />
    </FigureFrame>
  )
}
