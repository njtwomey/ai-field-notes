import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import { type Figure, niceRange, type Range, unionRange } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { negativeBinomial, poisson } from 'omai-engine/dists'
import { item, toFlat } from 'omai-engine/tensor'

/** An axis range that grows to cover each new fit of the data and never shrinks, so the axis holds still. */
function useHeldRange(fit: Range): Range {
  const [held, setHeld] = useState<Range>(fit)
  const next = unionRange([held, fit]) ?? fit
  if (next[0] !== held[0] || next[1] !== held[1]) setHeld(next)
  return next
}

/** r rounded to two significant figures, as the dispersion field shows it. */
const twoFigures = (v: number) => Number(v.toPrecision(2))

/** A negative binomial and a Poisson with the same mean, as the dispersion parameter r varies. */
export function Overdispersion() {
  const tk = useTokens()
  // The dispersion is held as log10 r, shown and typed as r.
  const { values: state, set } = useParams({ mean: 5, logR: 0.5 })
  const r = twoFigures(10 ** state.logR)
  const p = r / (r + state.mean)

  const result = useMemo(() => {
    const nb = negativeBinomial(r, p)
    const po = poisson(state.mean)
    const variance = item(nb.variance())
    const sd = Math.sqrt(variance)
    const kMax = Math.min(150, Math.max(15, Math.ceil(state.mean + 5 * sd)))
    const ks = Array.from({ length: kMax + 1 }, (_, k) => k)
    return {
      ks,
      kMax,
      nb: toFlat(nb.prob(ks)),
      po: toFlat(po.prob(ks)),
      variance,
      poissonVariance: item(po.variance()),
      zeroNegativeBinomial: item(nb.prob(0)),
      zeroPoisson: item(po.prob(0)),
    }
  }, [state.mean, r, p])

  const kRange = useHeldRange(niceRange([0, result.kMax]))
  const pRange = useHeldRange(niceRange([0, Math.max(...result.nb, ...result.po) * 1.04]))

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([{ name: 'negative binomial', x: result.ks, y: result.nb, colour: tk.tab0 }]),
          lines([{ name: 'Poisson, same mean', x: result.ks, y: result.po, colour: tk.tab1, dash: 'dashed' }]),
        ],
        { figure: fig, x: { label: 'k', limits: kRange }, y: { label: 'P(X = k)', limits: pRange } },
      ),
    [result, kRange, pRange, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Same mean, more spread"
      caption="Both distributions have mean μ. The negative binomial (points) has variance μ + μ²/r, the Poisson (dashed) has variance μ. Small r gives a long right tail and many more zeros. As r grows the negative binomial approaches the Poisson."
      controls={
        <>
          <NumberField
            label="mean μ"
            value={state.mean}
            onChange={(mean) => set({ mean })}
            min={0.5}
            max={20}
            step={0.5}
          />
          <NumberField
            label="dispersion r"
            value={10 ** state.logR}
            onChange={(v) => set({ logR: Math.min(2, Math.max(-0.3, Math.log10(v))) })}
            min={10 ** -0.3}
            max={100}
            log
            format={(v) => String(twoFigures(v))}
          />
        </>
      }
      readouts={[
        { label: 'p = r/(r + μ)', value: formatNumber(p) },
        { label: 'variance, negative binomial', value: formatNumber(result.variance) },
        { label: 'variance, Poisson', value: formatNumber(result.poissonVariance) },
        { label: 'P(X = 0), negative binomial', value: formatNumber(result.zeroNegativeBinomial) },
        { label: 'P(X = 0), Poisson', value: formatNumber(result.zeroPoisson) },
      ]}
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
