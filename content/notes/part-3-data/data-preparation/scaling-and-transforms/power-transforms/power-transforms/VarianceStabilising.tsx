import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Choice } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { negativeBinomial, poisson } from 'omai-engine/dists'
import { keyFromPath } from 'omai-engine/random'
import { item, log1p, sqrt, variance } from 'omai-engine/tensor'

const DRAWS = 3000
/** Means from 0.25 to 128, evenly spaced on a log scale. */
const MEANS = Array.from({ length: 19 }, (_, i) => 0.25 * 2 ** (i / 2))

type Family = 'poisson' | 'negative-binomial'
const FAMILIES: { value: Family; label: string }[] = [
  { value: 'poisson', label: 'Poisson' },
  { value: 'negative-binomial', label: 'negative binomial' },
]

/** How the variance of counts, and of their square root and logarithm, changes with the mean. */
export function VarianceStabilising() {
  const { values, set } = useParams({ family: 'poisson' as Family, r: 2 })
  const { family, r } = values
  const view = useMemo(() => {
    const raw: number[] = []
    const root: number[] = []
    const log: number[] = []
    MEANS.forEach((mu, i) => {
      // The negative binomial with r successes and mean μ has p = r / (r + μ) and variance μ + μ²/r.
      const dist = family === 'poisson' ? poisson(mu) : negativeBinomial(r, r / (r + mu))
      const x = dist.sample(keyFromPath(0, 'variance-stabilising', family, i), [DRAWS])
      raw.push(item(variance(x)))
      root.push(item(variance(sqrt(x))))
      log.push(item(variance(log1p(x))))
    })
    return { raw, root, log }
  }, [family, r])
  const last = MEANS.length - 1
  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'variance of x', x: MEANS, y: view.raw, colour: t.tab0, markers: true },
            { name: 'variance of $\\sqrt{x}$', x: MEANS, y: view.root, colour: t.tab1, markers: true },
            { name: 'variance of $\\log(1 + x)$', x: MEANS, y: view.log, colour: t.tab2, markers: true },
            {
              name: '$1/4$',
              x: [MEANS[0], MEANS[last]],
              y: [0.25, 0.25],
              colour: t.muted,
              width: 1,
              opacity: 0.7,
              dash: 'dashed',
            },
          ]),
        ],
        { figure: fig, x: { label: 'mean $\\mu$', scale: 'log' }, y: { label: 'variance', scale: 'log' } },
      ),
    [view, last, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Variance against mean, before and after a transform"
      caption={`For each mean $\\mu$ from 0.25 to 128, ${DRAWS} counts $x$ are drawn and three variances are measured: of the counts (blue), of their square roots (orange) and of $\\log(1 + x)$ (green). Both axes are logarithmic. Poisson counts have variance $\\mu$, a line of slope 1; their square roots have variance close to $1/4$ (grey, dashed) once $\\mu$ exceeds about 3, which is what variance-stabilising means. $\\log(1 + x)$ over-corrects Poisson counts: its variance keeps falling, roughly as $1/\\mu$. Negative binomial counts have variance $\\mu + \\mu^2/r$, and for them the logarithm stabilises the variance at large μ while the square root does not.`}
      controls={
        <>
          <Choice label="counts" value={family} options={FAMILIES} onChange={(v) => set({ family: v })} />
          <NumberField
            label="negative binomial $r$"
            value={r}
            onChange={(v) => set({ r: v })}
            min={0.5}
            max={20}
            step={0.5}
          />
        </>
      }
      readouts={[
        { label: `variance of x at μ = ${MEANS[last]}`, value: formatNumber(view.raw[last]) },
        { label: 'of $\\sqrt{x}$', value: formatNumber(view.root[last]) },
        { label: 'of $\\log(1 + x)$', value: formatNumber(view.log[last]) },
      ]}
    >
      <ResponsiveChart aspect={2} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
