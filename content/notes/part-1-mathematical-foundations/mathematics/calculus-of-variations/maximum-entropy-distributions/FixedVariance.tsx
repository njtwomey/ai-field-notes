import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import { extentOf, type Figure, niceRange, padRange, type Range, unionRange } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber, type Tokens } from 'omai-render/theme'
import { laplace, logistic, normal, uniform } from 'omai-engine/dists'
import { item, linspace, toFlat } from 'omai-engine/tensor'

/** The site palette's colour of categorical slot k, from the theme tokens. */
const slotColour = (t: Tokens, k: number): string =>
  [t.tab0, t.tab1, t.tab2, t.tab3, t.tab4, t.tab5, t.tab6, t.tab7][k] ?? t.fg

/** Four zero-mean densities (omai-engine's distributions) scaled to the same standard deviation σ. */
function family(sigma: number) {
  const b = sigma / Math.SQRT2 // Laplace scale: variance 2b²
  const s = (sigma * Math.sqrt(3)) / Math.PI // logistic scale: variance π²s²/3
  const w = sigma * Math.sqrt(3) // uniform half-width: variance w²/3
  return [
    { name: 'Gaussian', dist: normal(0, sigma) },
    { name: 'logistic', dist: logistic(0, s) },
    { name: 'Laplace', dist: laplace(0, b) },
    { name: 'uniform', dist: uniform(-w, w) },
  ].map(({ name, dist }) => ({ name, dist, entropy: item(dist.entropy()) }))
}

/** An axis range that grows to cover each new fit of the data and never shrinks, so the axis holds still. */
function useHeldRange(fit: Range): Range {
  const [held, setHeld] = useState<Range>(fit)
  const next = unionRange([held, fit]) ?? fit
  if (next[0] !== held[0] || next[1] !== held[1]) setHeld(next)
  return next
}

/**
 * Densities with equal variance and their entropies. The Gaussian always has the largest entropy, by the same margin
 * for every σ, because changing σ adds log σ to every entropy.
 */
export function FixedVariance() {
  const tokens = useTokens()
  const { values, set } = useParams({ sigma: 1 })
  const { sigma } = values
  const members = useMemo(() => family(sigma), [sigma])
  const xs = useMemo(() => toFlat(linspace(-4 * sigma, 4 * sigma, 401)), [sigma])
  const curves = useMemo(
    () => members.map((m, i) => ({ name: m.name, x: xs, y: toFlat(m.dist.prob(xs)), colour: slotColour(tokens, i) })),
    [members, xs, tokens],
  )
  const xRange = useHeldRange(niceRange(padRange(extentOf(xs) ?? [-4, 4], 0.04)))
  const yRange = useHeldRange(niceRange(padRange(extentOf(curves.flatMap((c) => c.y)) ?? [0, 1], 0.04)))
  const build = useCallback(
    (fig: Figure) =>
      cartesian([lines(curves)], {
        figure: fig,
        x: { label: 'x', limits: xRange },
        y: { label: 'density', limits: yRange },
      }),
    [curves, xRange, yRange],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Same variance, different entropy"
      caption="Four densities with mean 0 and the same standard deviation σ. Among all densities on the real line with a given variance, the Gaussian has the largest entropy; the others are more concentrated somewhere, which lowers their entropy. Changing σ shifts every entropy by the same log σ, so the ranking and the gaps never change."
      controls={
        <NumberField
          label="standard deviation σ"
          value={sigma}
          onChange={(v) => set({ sigma: v })}
          min={0.5}
          max={2}
          step={0.05}
        />
      }
      readouts={members.map((m) => ({ label: `${m.name} entropy`, value: formatNumber(m.entropy) }))}
    >
      <ResponsiveChart aspect={2.4} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
