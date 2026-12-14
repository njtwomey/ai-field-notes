import { useCallback } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'

const EPS = Array.from({ length: 200 }, (_, i) => 0.005 + (0.995 * i) / 199)
const LOGS = 10000

/**
 * Second moment of the importance weight for an ε-greedy logging policy over K arms and a deterministic target that
 * disagrees with the logging policy's greedy arm on a fraction ρ of contexts.
 */
const secondMoment = (eps: number, k: number, rho: number) => (1 - rho) / (1 - eps + eps / k) + (rho * k) / eps

/** Effective sample size per logged row, 1 / E[w²], against the logging policy's exploration rate. */
export function LoggingOverlap() {
  const tk = useTokens()
  const { values, set } = useParams({ eps: 0.1, rho: 0.2, arms: 4 })
  const { eps, rho: r, arms: k } = values

  const build = useCallback(
    (fig: Figure) => {
      const curve = (value: number) => EPS.map((e) => 1 / secondMoment(e, k, value))
      return cartesian(
        [
          lines([
            {
              name: `target disagrees on ${Math.round(100 * r)}% of contexts`,
              x: EPS,
              y: curve(r),
              colour: tk.tab0,
              width: 2,
            },
            { name: 'target = logging greedy arm', x: EPS, y: curve(0), colour: tk.muted, width: 1, opacity: 0.7 },
            { name: 'target always disagrees', x: EPS, y: curve(1), colour: tk.muted, width: 1, opacity: 0.7 },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'logging exploration $\\varepsilon$', limits: [0, 1] },
          y: { label: 'effective sample size per row', limits: [0, 1] },
        },
      )
    },
    [k, r, tk],
  )

  const m2 = secondMoment(eps, k, r)
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="What exploration buys for later evaluation"
      caption="An $\varepsilon$-greedy logging policy over $K$ arms: it plays its greedy arm with probability $1 - \varepsilon + \varepsilon/K$ and each other arm with probability $\varepsilon/K$. A deterministic target policy agrees with the greedy arm on some contexts and picks another arm on a fraction $\rho$ of them. The chart shows the effective sample size per logged row, $1/\mathbb{E}[w^2]$, as $\varepsilon$ varies; drag the guide to set $\varepsilon$. Where the target disagrees, each matching row carries weight $K/\varepsilon$, so a small $\varepsilon$ makes the log almost useless for evaluating a different policy. The grey curves are the extremes $\rho = 0$ and $\rho = 1$."
      controls={
        <>
          <NumberField
            label="logging exploration $\varepsilon$"
            value={eps}
            onChange={(v) => set({ eps: v })}
            min={0.005}
            max={1}
            step={0.005}
            format={(v) => v.toFixed(3)}
          />
          <NumberField
            label="disagreement $\rho$"
            value={r}
            onChange={(v) => set({ rho: v })}
            min={0}
            max={1}
            step={0.01}
          />
          <NumberField
            label="arms $K$"
            value={k}
            onChange={(v) => set({ arms: v })}
            min={2}
            max={20}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'weight where the target agrees', value: formatNumber(1 / (1 - eps + eps / k)) },
        { label: 'weight where it disagrees, K/ε', value: formatNumber(k / eps) },
        { label: 'E[w²]', value: formatNumber(m2) },
        { label: `effective size of ${LOGS.toLocaleString()} logs`, value: Math.round(LOGS / m2).toLocaleString() },
        { label: 'IPS standard error at most', value: formatNumber(Math.sqrt(m2 / LOGS)) },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 280}
        narrowAspect={1.4}
        build={build}
        overlay={
          <DraggableLine
            colour={tk.tab1}
            axis="x"
            value={eps}
            onChange={(v) => set({ eps: v })}
            min={0.005}
            max={1}
            step={0.005}
            label="$\varepsilon$"
          />
        }
      />
    </FigureFrame>
  )
}
