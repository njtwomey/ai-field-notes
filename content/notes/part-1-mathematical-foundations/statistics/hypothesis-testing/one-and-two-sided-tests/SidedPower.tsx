import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { ndtr, ndtri } from 'omai-engine/numerics/special'
import { item, linspace, toFlat } from 'omai-engine/tensor'

/** Power of the one-sided (H₁: μ > μ₀) and two-sided z-tests as functions of the true standardised effect δ. */
export function SidedPower() {
  const tokens = useTokens()
  const { values, set } = useParams({ effect: 0.3, n: 25, alpha: 0.05 })

  const result = useMemo(() => {
    const one = item(ndtri(1 - values.alpha))
    const two = item(ndtri(1 - values.alpha / 2))
    const oneSided = (d: number) => 1 - item(ndtr(one - d * Math.sqrt(values.n)))
    const twoSided = (d: number) => {
      const s = d * Math.sqrt(values.n)
      return 1 - item(ndtr(two - s)) + item(ndtr(-two - s))
    }
    const ds = toFlat(linspace(-1, 1, 201))
    return { ds, ones: ds.map(oneSided), twos: ds.map(twoSided), one, two, oneSided, twoSided }
  }, [values.n, values.alpha])

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'one-sided, H₁: μ > μ₀', x: result.ds, y: result.ones, colour: tokens.tab0 },
            { name: 'two-sided, H₁: μ ≠ μ₀', x: result.ds, y: result.twos, colour: tokens.tab1 },
            { name: 'α', x: [-1, 1], y: [values.alpha, values.alpha], colour: tokens.tab2, dash: 'dashed' },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'true effect δ', limits: [-1, 1] },
          y: { label: 'P(reject H₀)', limits: [0, 1] },
        },
      ),
    [result, values.alpha, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Where each test spends its α"
      caption="Power of a $z$-test against a true standardised effect $\delta$. The one-sided test is more powerful for $\delta > 0$ and has almost no power for $\delta < 0$. The two-sided test is symmetric. Both reject a true null ($\delta = 0$) with probability $\alpha$ (dashed). Drag the line labelled $\delta$, or use its slider, to read both powers."
      controls={
        <>
          <NumberField
            label="true effect δ (standard deviations)"
            value={values.effect}
            onChange={(v) => set({ effect: v })}
            min={-1}
            max={1}
            step={0.01}
          />
          <NumberField
            label="observations n"
            value={values.n}
            onChange={(v) => set({ n: v })}
            min={5}
            max={200}
            step={1}
            integer
          />
          <NumberField
            label="significance level α"
            value={values.alpha}
            onChange={(v) => set({ alpha: v })}
            min={0.01}
            max={0.2}
            step={0.01}
          />
        </>
      }
      readouts={[
        { label: 'critical z, one-sided', value: formatNumber(result.one) },
        { label: 'critical |z|, two-sided', value: formatNumber(result.two) },
        { label: 'power, one-sided', value: formatNumber(result.oneSided(values.effect)) },
        { label: 'power, two-sided', value: formatNumber(result.twoSided(values.effect)) },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 300}
        narrowAspect={1.4}
        build={build}
        overlay={
          <DraggableLine
            colour={tokens.tab3}
            axis="x"
            value={values.effect}
            onChange={(v) => set({ effect: Math.min(1, Math.max(-1, v)) })}
            min={-1}
            max={1}
            step={0.01}
            label="δ"
          />
        }
      />
    </FigureFrame>
  )
}
