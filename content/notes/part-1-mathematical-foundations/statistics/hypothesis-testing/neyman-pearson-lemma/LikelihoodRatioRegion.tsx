import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import { type Figure, niceRange, type Range, unionRange } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { ndtr, ndtri, normalPdf } from 'omai-engine/numerics/special'
import { item, linspace, toFlat } from 'omai-engine/tensor'

/** An axis range that grows to cover each new fit of the data and never shrinks, so the axis holds still. */
function useHeldRange(fit: Range): Range {
  const [held, setHeld] = useState<Range>(fit)
  const next = unionRange([held, fit]) ?? fit
  if (next[0] !== held[0] || next[1] !== held[1]) setHeld(next)
  return next
}

/** An upper axis limit that grows with the data and never shrinks. */
function useHeldTop(peak: number): number {
  const [held, setHeld] = useState(peak)
  if (peak > held) setHeld(peak)
  return Math.max(held, peak)
}

/**
 * One observation X, H₀: X ~ N(0, 1) against H₁: X ~ N(0, σ₁²). The likelihood ratio depends on x only through x², so
 * the most powerful test rejects for large |x| when σ₁ > 1 and for small |x| when σ₁ < 1.
 */
export function LikelihoodRatioRegion() {
  const tokens = useTokens()
  const { values, set } = useParams({ sigma: 2, alpha: 0.05 })

  const result = useMemo(() => {
    const wider = values.sigma > 1
    // Critical value on |x|: P₀(|X| ≥ c) = α when σ₁ > 1, P₀(|X| ≤ c) = α when σ₁ < 1.
    const c = wider ? item(ndtri(1 - values.alpha / 2)) : item(ndtri((1 + values.alpha) / 2))
    const h1 = (x: number) => item(normalPdf(x / values.sigma)) / values.sigma
    const lim = Math.max(4, 4 * values.sigma)
    const xs = toFlat(linspace(-lim, lim, 600))
    const region = (keep: (x: number) => boolean) => {
      const inside = xs.filter(keep)
      return { x: inside, y: inside.map(h1) }
    }
    const regions = wider ? [region((x) => x <= -c), region((x) => x >= c)] : [region((x) => Math.abs(x) <= c)]
    const h0 = xs.map((v: number) => item(normalPdf(v)))
    const hy = xs.map(h1)
    const lrPower = wider ? 2 * (1 - item(ndtr(c / values.sigma))) : 2 * item(ndtr(c / values.sigma)) - 1
    const upperPower = 1 - item(ndtr(item(ndtri(1 - values.alpha)) / values.sigma))
    return { xs, h0, hy, regions, lim, peak: Math.max(...h0, ...hy), lrPower, upperPower, c, wider }
  }, [values.sigma, values.alpha])

  const xRange = useHeldRange([-result.lim, result.lim])
  const top = useHeldTop(niceRange([0, result.peak * 1.04])[1])
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'H₀: N(0, 1)', x: result.xs, y: result.h0, colour: tokens.tab0 },
            { name: 'H₁: N(0, σ₁²)', x: result.xs, y: result.hy, colour: tokens.tab1 },
            ...result.regions.map((r) => ({
              name: 'power of the LR test',
              ...r,
              colour: tokens.tab1,
              area: true,
              width: 0,
            })),
          ]),
        ],
        {
          figure: fig,
          x: { label: 'observation x', limits: xRange },
          y: { label: 'density', limits: [0, top] },
        },
      ),
    [result, xRange, top, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The likelihood ratio chooses the critical region"
      caption="Under H₁ the observation has standard deviation σ₁ instead of 1. The shaded area is the most powerful critical region at level α, weighted by the H₁ density: its area is the power. When σ₁ > 1 the region is both tails; when σ₁ < 1 it is a narrow band around zero. An upper-tailed test at the same level is much weaker."
      controls={
        <>
          <NumberField
            label="σ₁ under H₁"
            value={values.sigma}
            onChange={(v) => set({ sigma: v })}
            min={0.3}
            max={3}
            step={0.05}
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
        {
          label: 'LR critical region',
          value: result.wider ? `|x| ≥ ${formatNumber(result.c)}` : `|x| ≤ ${formatNumber(result.c)}`,
        },
        { label: 'power, LR test', value: formatNumber(result.lrPower) },
        { label: 'power, upper-tailed test', value: formatNumber(result.upperPower) },
      ]}
    >
      <ResponsiveChart aspect={720 / 300} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
