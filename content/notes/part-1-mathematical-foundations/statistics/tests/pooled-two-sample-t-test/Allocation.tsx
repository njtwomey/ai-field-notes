import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { powerTTest } from 'omai-engine/stats'

/** Power of the pooled two-sample t-test against a standardised difference d, as the total N is split n₁ + n₂. */
export function Allocation() {
  const tokens = useTokens()
  const { values, set } = useParams({ total: 40, n1: 10, d: 0.8, alpha: 0.05 })
  const total = values.total
  const split = Math.min(Math.max(values.n1, 2), total - 2)

  const result = useMemo(() => {
    const power = (a: number) =>
      powerTTest({ effectSize: values.d, nobs: a, ratio: (total - a) / a, alpha: values.alpha, kind: 'two-sample' })
    const xs = Array.from({ length: total - 3 }, (_, i) => i + 2)
    return { xs, ys: xs.map(power), power }
  }, [total, values.d, values.alpha])

  const build = useCallback(
    (fig: Figure) =>
      cartesian([lines([{ name: 'power', x: result.xs, y: result.ys, colour: tokens.tab0 }])], {
        figure: fig,
        x: { label: 'observations in group 1', limits: [0, total] },
        y: { label: 'power', limits: [0, 1] },
      }),
    [result, total, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Unequal groups waste observations"
      caption="Power of the pooled $t$-test for a fixed total number of observations, as a function of how many go to group 1. The standard error of the difference, $\sigma\sqrt{1/n_1 + 1/n_2}$, is smallest for equal groups, so power peaks there. Mild imbalance costs little; strong imbalance costs a lot. Drag the line labelled $n_1$, or use its slider, to change the split."
      controls={
        <>
          <NumberField
            label="total N"
            value={total}
            onChange={(v) => set({ total: v })}
            min={10}
            max={200}
            step={2}
            integer
            ladder={[20, 40, 100, 200]}
          />
          <NumberField
            label="observations in group 1, n₁"
            value={values.n1}
            onChange={(v) => set({ n1: v })}
            min={2}
            max={198}
            step={1}
            integer
          />
          <NumberField
            label="true effect d"
            value={values.d}
            onChange={(v) => set({ d: v })}
            min={0.1}
            max={2}
            step={0.05}
          />
          <NumberField
            label="significance level α"
            value={values.alpha}
            onChange={(v) => set({ alpha: v })}
            min={0.01}
            max={0.1}
            step={0.005}
          />
        </>
      }
      readouts={[
        { label: 'split', value: `${split} + ${total - split}` },
        { label: 'power', value: formatNumber(result.power(split)) },
        { label: 'power, equal split', value: formatNumber(result.power(Math.floor(total / 2))) },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 280}
        narrowAspect={1.4}
        build={build}
        overlay={
          <DraggableLine
            colour={tokens.tab1}
            axis="x"
            value={split}
            onChange={(x) => set({ n1: Math.min(total - 2, Math.max(2, Math.round(x))) })}
            min={2}
            max={total - 2}
            step={1}
            label="n₁"
          />
        }
      />
    </FigureFrame>
  )
}
