import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  useHeldRange,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { fitRange } from 'omai-render/figure'

const MAX_DAYS = 56

/** The effect decays exponentially from τ₀ to τ∞ with time constant λ; its average over [0, T] is the estimate. */
function averageEffect(t0: number, tInf: number, lambda: number, T: number): number {
  return tInf + ((t0 - tInf) * lambda * (1 - Math.exp(-T / lambda))) / T
}

/**
 * A novelty (τ₀ > τ∞) or primacy (τ₀ < τ∞) effect, with every user first exposed on day 0. The experiment's estimate
 * after T days is the average of the daily effect over those days.
 */
export function NoveltyDecay() {
  const t = useTokens()
  const { values, set } = useParams({ days: 14, t0: 5, tInf: 1, lambda: 3 })
  const { days, t0, tInf, lambda } = values

  const curves = useMemo(() => {
    const ts = Array.from({ length: MAX_DAYS * 4 + 1 }, (_, i) => i / 4)
    const later = ts.filter((v) => v > 0)
    return {
      ts,
      effect: ts.map((v) => tInf + (t0 - tInf) * Math.exp(-v / lambda)),
      later,
      estimate: later.map((v) => averageEffect(t0, tInf, lambda, v)),
    }
  }, [t0, tInf, lambda])

  const estimate = averageEffect(t0, tInf, lambda, days)

  const yRange = useHeldRange(fitRange([...curves.effect, ...curves.estimate, tInf], [0, 1], 0.04))
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'effect on day $t$', x: curves.ts, y: curves.effect, colour: t.tab0, width: 2 },
            { name: 'estimate from days 0 to $t$', x: curves.later, y: curves.estimate, colour: t.tab1, width: 2 },
            { name: 'long-run effect', x: [0, MAX_DAYS], y: [tInf, tInf], colour: t.fg, dash: 'dashed', width: 2 },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'days since first exposure', limits: [0, MAX_DAYS] },
          y: { label: 'treatment effect (%)', limits: yRange },
        },
      ),
    [curves, tInf, yRange, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A decaying effect and the estimate it produces"
      caption="The treatment effect on a user $t$ days after first exposure moves from $\tau_0$ to the long-run value $\tau_\infty$ (dashed) with time constant $\lambda$. With $\tau_0$ above $\tau_\infty$ it is a novelty effect; below, a primacy effect. An experiment that runs for $T$ days and averages over them reports the second curve, which approaches $\tau_\infty$ only slowly, as $\lambda/T$. Drag the line labelled $T$, or use its slider, to change the experiment's length."
      controls={
        <>
          <NumberField
            label="experiment length $T$ (days)"
            value={days}
            onChange={(v) => set({ days: v })}
            min={1}
            max={MAX_DAYS}
            step={1}
            integer
          />
          <NumberField
            label="initial effect $\tau_0$ (%)"
            value={t0}
            onChange={(v) => set({ t0: v })}
            min={-5}
            max={10}
            step={0.5}
          />
          <NumberField
            label="long-run effect $\tau_\infty$ (%)"
            value={tInf}
            onChange={(v) => set({ tInf: v })}
            min={-5}
            max={5}
            step={0.5}
          />
          <NumberField
            label="time constant $\lambda$ (days)"
            value={lambda}
            onChange={(v) => set({ lambda: v })}
            min={0.5}
            max={14}
            step={0.5}
          />
        </>
      }
      readouts={[
        { label: 'estimate after $T$ days (%)', value: formatNumber(estimate) },
        { label: 'long-run effect (%)', value: formatNumber(tInf) },
        { label: 'bias (points)', value: formatNumber(estimate - tInf) },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 300}
        narrowAspect={1.4}
        build={build}
        overlay={
          <DraggableLine
            colour={t.tab2}
            axis="x"
            value={days}
            onChange={(x) => set({ days: Math.min(MAX_DAYS, Math.max(1, Math.round(x))) })}
            min={1}
            max={MAX_DAYS}
            step={1}
            label="$T$"
          />
        }
      />
    </FigureFrame>
  )
}
