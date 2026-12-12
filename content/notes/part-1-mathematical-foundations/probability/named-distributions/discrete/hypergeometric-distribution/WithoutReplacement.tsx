import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import { type Figure, niceRange, type Range, unionRange } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { binomial, hypergeometric } from 'omai-engine/dists'
import { totalVariation } from 'omai-engine/information'
import { item, toFlat } from 'omai-engine/tensor'

/** An axis range that grows to cover each new fit of the data and never shrinks, so the axis holds still. */
function useHeldRange(fit: Range): Range {
  const [held, setHeld] = useState<Range>(fit)
  const next = unionRange([held, fit]) ?? fit
  if (next[0] !== held[0] || next[1] !== held[1]) setHeld(next)
  return next
}

/** Drawing without replacement (hypergeometric) against with replacement (binomial) as the population grows. */
export function WithoutReplacement() {
  const tk = useTokens()
  const { values: state, set } = useParams({ n: 10, share: 0.4, population: 20 })
  const { n, share } = state
  // The population holds at least the n items drawn.
  const N = Math.max(n, state.population)
  const K = Math.round(share * N)
  const p = K / N

  const result = useMemo(() => {
    const ks = Array.from({ length: n + 1 }, (_, k) => k)
    const hyperLaw = hypergeometric(N, K, n)
    const binomLaw = binomial(n, p)
    const hyperProb = hyperLaw.prob(ks)
    const binomProb = binomLaw.prob(ks)
    const hyper = toFlat(hyperProb)
    const binom = toFlat(binomProb)
    // Total variation, half the summed absolute difference of the two pmfs over 0..n (both already sum to one).
    const tv = item(totalVariation(hyperProb, binomProb, { normalise: false }))
    return {
      ks,
      hyper,
      binom,
      tv,
      variance: item(hyperLaw.variance()),
      binomialVariance: item(binomLaw.variance()),
    }
  }, [N, K, n, p])

  const fpc = N === 1 ? 0 : (N - n) / (N - 1)
  const kRange = useHeldRange(niceRange([0, n]))
  const pRange = useHeldRange(niceRange([0, Math.max(...result.hyper, ...result.binom) * 1.04]))

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([{ name: 'without replacement (hypergeometric)', x: result.ks, y: result.hyper, colour: tk.tab0 }]),
          lines([
            { name: 'with replacement (binomial)', x: result.ks, y: result.binom, colour: tk.tab1, dash: 'dashed' },
          ]),
        ],
        { figure: fig, x: { label: 'successes drawn k', limits: kRange }, y: { label: 'P(X = k)', limits: pRange } },
      ),
    [result, kRange, pRange, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Sampling without replacement"
      caption="Draw n items from a population of N, a fraction K/N of which are successes. Without replacement (points) the count is hypergeometric. With replacement (dashed) it is binomial with p = K/N. Both have mean np. Without replacement the variance is smaller by the factor (N − n)/(N − 1). Grow N and the two coincide; shrink N towards n and the hypergeometric narrows until, at N = n, the count is always K."
      controls={
        <>
          <NumberField
            label="draws n"
            value={n}
            onChange={(v) => set({ n: v })}
            min={1}
            max={40}
            integer
            ladder={[5, 10, 20, 40]}
          />
          <NumberField
            label="success fraction K/N"
            value={share}
            onChange={(v) => set({ share: v })}
            min={0.05}
            max={0.95}
            step={0.05}
          />
          <NumberField
            label="population N"
            value={state.population}
            onChange={(v) => set({ population: v })}
            min={1}
            max={2000}
            integer
            log
            ladder={[10, 20, 50, 200, 2000]}
          />
        </>
      }
      readouts={[
        { label: 'N', value: N },
        { label: 'K', value: K },
        { label: '(N − n)/(N − 1)', value: formatNumber(fpc) },
        { label: 'variance, hypergeometric', value: formatNumber(result.variance) },
        { label: 'variance, binomial', value: formatNumber(result.binomialVariance) },
        { label: 'total-variation distance', value: formatNumber(result.tv) },
      ]}
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
