import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import { type Figure, niceRange, type Range, unionRange } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { binomial, poisson } from 'omai-engine/dists'
import { totalVariation } from 'omai-engine/information'
import { item, toFlat } from 'omai-engine/tensor'

/** An axis range that grows to cover each new fit of the data and never shrinks, so the axis holds still. */
function useHeldRange(fit: Range): Range {
  const [held, setHeld] = useState<Range>(fit)
  const next = unionRange([held, fit]) ?? fit
  if (next[0] !== held[0] || next[1] !== held[1]) setHeld(next)
  return next
}

/** Binomial(n, λ/n) against Poisson(λ) as n grows, with the total-variation distance and Le Cam's bound. */
export function BinomialLimit() {
  const tk = useTokens()
  const { values: state, set } = useParams({ lambda: 3, pieces: 10 })
  const lambda = state.lambda
  // Each piece holds an event with probability λ/n ≤ 1.
  const n = Math.max(Math.ceil(lambda), state.pieces)

  const result = useMemo(() => {
    const kMax = Math.max(12, Math.ceil(lambda + 5 * Math.sqrt(lambda)))
    const ks = Array.from({ length: kMax + 1 }, (_, k) => k)
    const poisProb = poisson(lambda).prob(ks)
    const binomProb = binomial(n, lambda / n).prob(ks)
    const pois = toFlat(poisProb)
    const binom = toFlat(binomProb)
    // Total variation over 0..kMax, without renormalising; mass beyond kMax is negligible for the ranges plotted.
    const tv = item(totalVariation(poisProb, binomProb, { normalise: false }))
    return { ks, pois, binom, tv, kMax }
  }, [lambda, n])

  const kRange = useHeldRange(niceRange([0, result.kMax]))
  const pRange = useHeldRange(niceRange([0, Math.max(...result.pois, ...result.binom) * 1.04]))

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([{ name: 'Poisson(λ)', x: result.ks, y: result.pois, colour: tk.tab0 }]),
          lines([{ name: 'Binomial(n, λ/n)', x: result.ks, y: result.binom, colour: tk.tab1, dash: 'dashed' }]),
        ],
        { figure: fig, x: { label: 'k', limits: kRange }, y: { label: 'P(X = k)', limits: pRange } },
      ),
    [result, kRange, pRange, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The law of rare events"
      caption="Split an interval into n pieces, each holding an event with probability λ/n. As n grows, the binomial count (dashed) approaches the Poisson pmf (points). The distance between them is bounded by λ²/n."
      controls={
        <>
          <NumberField
            label="rate λ"
            value={lambda}
            onChange={(v) => set({ lambda: v })}
            min={0.5}
            max={10}
            step={0.5}
          />
          <NumberField
            label="pieces n"
            value={state.pieces}
            onChange={(v) => set({ pieces: v })}
            min={3}
            max={1000}
            integer
            log
            ladder={[10, 30, 100, 1000]}
          />
        </>
      }
      readouts={[
        { label: 'n', value: n },
        { label: 'p = λ/n', value: formatNumber(lambda / n) },
        { label: 'total-variation distance', value: formatNumber(result.tv) },
        { label: 'Le Cam bound λ²/n', value: formatNumber((lambda * lambda) / n) },
      ]}
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
