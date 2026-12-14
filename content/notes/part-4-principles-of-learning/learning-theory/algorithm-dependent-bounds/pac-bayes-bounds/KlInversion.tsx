import { useCallback, useMemo } from 'react'
import { klBernoulli } from 'omai-engine/learn'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'

const P_MAX = 0.3
const BUDGET_MAX = 200
const GRID = Array.from({ length: 600 }, (_, j) => ((j + 0.5) * P_MAX) / 600)
const fmt = (v: number) => formatNumber(Number(v.toPrecision(3)))

/**
 * The kl form of the PAC-Bayes bound reads: the true Gibbs risk p satisfies m·kl(q̂ ‖ p) ≤ KL(Q‖P) + ln(2√m/δ), where q̂
 * is the empirical Gibbs risk. The bound is the largest p where the scaled divergence curve stays below that budget.
 * The curve is steep near q̂ = 0, so small empirical risks give tight bounds. (The y axis is in nats rather than
 * nats per example because guide lines are placed to two decimals.)
 */
export function KlInversion() {
  const t = useTokens()
  const { values, set } = useParams({ q: 0.05, budget: 58.3, m: 10000 })
  const { q, budget, m } = values
  const curve = useMemo(() => GRID.map((p) => m * klBernoulli(q, p)), [q, m])
  const zero = useMemo(() => GRID.map((p) => m * klBernoulli(0, p)), [m])
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: '$m \\cdot \\mathrm{kl}(0 \\,\\|\\, p)$',
              x: GRID,
              y: zero,
              colour: t.muted,
              width: 1,
              opacity: 0.7,
              dash: 'dashed',
            },
            { name: '$m \\cdot \\mathrm{kl}(\\hat{q} \\,\\|\\, p)$', x: GRID, y: curve, colour: t.tab0, width: 2 },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'true Gibbs risk $p$', limits: [0, P_MAX] },
          y: { label: '$m \\cdot \\mathrm{kl}(\\hat{q} \\,\\|\\, p)$ in nats', limits: [0, BUDGET_MAX] },
        },
      ),
    [curve, zero, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Reading a kl bound off the divergence curve"
      controls={
        <NumberField
          label="training examples $m$"
          value={m}
          onChange={(v) => set({ m: v })}
          min={100}
          max={1000000}
          integer
          log
          ladder={[1000, 10000, 100000]}
        />
      }
      readouts={[
        { label: 'q̂', value: fmt(q) },
        { label: 'budget', value: `${fmt(budget)} nats` },
        { label: 'c = budget / m', value: fmt(budget / m) },
      ]}
      caption="The solid blue curve is $m \cdot \mathrm{kl}(\hat{q} \,\|\, p)$, where kl is the Kullback–Leibler divergence between Bernoulli laws with means $\hat{q}$ and $p$, as a function of the unknown true Gibbs risk $p$. The dashed grey curve is the same for $\hat{q} = 0$. The kl form of the PAC-Bayes bound says that, with probability at least $1 - \delta$, the true risk $p$ lies where the curve is at or below the horizontal budget $\mathrm{KL}(Q \,\|\, P) + \ln(2\sqrt{m}/\delta)$. The bound on $p$ is where the curve crosses the budget to the right of $\hat{q}$. Drag the vertical line to change $\hat{q}$ and the horizontal line to change the budget; a larger $m$ steepens both curves. At the opening values ($\hat{q} = 0.05$, $m = 10{,}000$, and a budget of 50 + 8.3 = 58.3 nats from $\mathrm{KL}(Q \,\|\, P) = 50$ and $\delta = 0.05$) the crossing is at $p = 0.077$, while the McAllester form $\hat{q} + \sqrt{\text{budget}/(2m)}$ gives 0.104. For $\hat{q} = 0$ the crossing is at $p = 0.0058$, about $\text{budget}/m$ itself rather than $\sqrt{\text{budget}/(2m)} = 0.054$: near zero empirical risk the kl form gives a rate of $1/m$ instead of $1/\sqrt{m}$."
    >
      <ResponsiveChart
        aspect={720 / 340}
        narrowAspect={1.2}
        build={build}
        overlay={
          <>
            <DraggableLine
              colour={t.tab1}
              axis="x"
              value={q}
              onChange={(v) => set({ q: v })}
              min={0}
              max={0.2}
              step={0.01}
              label="$\hat{q}$"
            />
            <DraggableLine
              colour={t.tab1}
              axis="y"
              value={budget}
              onChange={(v) => set({ budget: v })}
              min={1}
              max={BUDGET_MAX}
              step={0.1}
              label="budget"
            />
          </>
        }
      />
    </FigureFrame>
  )
}
