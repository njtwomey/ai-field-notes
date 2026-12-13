import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { binomial } from 'omai-engine/dists'
import { chebyshevBound, hoeffdingBound } from 'omai-engine/stats'
import { toFlat } from 'omai-engine/tensor'

const NS = Array.from({ length: 60 }, (_, i) => 10 * (i + 1))
const FLOOR = 1e-12

/** P(|X̄ − p| ≥ ε) for the mean of n Bernoulli(p) draws, summed exactly from the binomial pmf. */
function exactTail(n: number, p: number, eps: number): number {
  const pmf = toFlat(binomial(n, p).prob(Array.from({ length: n + 1 }, (_, k) => k)))
  let total = 0
  for (let k = 0; k <= n; k++) {
    // A small tolerance keeps k/n exactly at p ± ε inside the event despite rounding.
    if (Math.abs(k / n - p) >= eps - 1e-12) total += pmf[k]
  }
  return total
}

/** Exact two-sided tail of a Bernoulli mean against the Chebyshev and Hoeffding bounds, on a log scale. */
export function BoundsVsN() {
  const tk = useTokens()
  const { values: state, set } = useParams({ eps: 0.1, p: 0.5 })

  const curves = useMemo(() => {
    // Chebyshev on the mean: its variance is p(1 − p)/n.
    const chebyshev = NS.map((n) => chebyshevBound((state.p * (1 - state.p)) / n, state.eps))
    const hoeffding = NS.map((n) => hoeffdingBound(n, state.eps))
    const exact = NS.map((n) => Math.max(FLOOR, exactTail(n, state.p, state.eps)))
    return {
      exact,
      chebyshev: chebyshev.map((v) => Math.max(FLOOR, v)),
      hoeffding: hoeffding.map((v) => Math.max(FLOOR, v)),
    }
  }, [state.eps, state.p])

  // Smallest n (from the two formulas) that brings each bound down to 0.05.
  const nCheb = Math.ceil((state.p * (1 - state.p)) / (0.05 * state.eps ** 2))
  const nHoeff = Math.ceil(Math.log(2 / 0.05) / (2 * state.eps ** 2))

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'exact', x: NS, y: curves.exact, colour: tk.tab0 },
            { name: 'Chebyshev $p(1-p)/(n\\varepsilon^2)$', x: NS, y: curves.chebyshev, colour: tk.tab1 },
            { name: 'Hoeffding $2e^{-2n\\varepsilon^2}$', x: NS, y: curves.hoeffding, colour: tk.tab2 },
          ]),
        ],
        {
          figure: fig,
          x: { label: '$n$', limits: [NS[0] ?? 10, NS[NS.length - 1] ?? 600] },
          y: { label: '$P(|\\bar{X} - p| \\ge \\varepsilon)$', scale: 'log', limits: [FLOOR, 1] },
        },
      ),
    [curves, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Chebyshev and Hoeffding against the exact tail"
      caption="The probability that the mean of $n$ Bernoulli($p$) draws misses $p$ by at least $\varepsilon$. The Chebyshev bound falls like $1/n$, the Hoeffding bound and the exact tail fall exponentially. Hoeffding ignores the variance, so it is loosest when $p$ is near 0 or 1, where Chebyshev can win for small $n$."
      controls={
        <>
          <NumberField
            label="deviation $\varepsilon$"
            value={state.eps}
            onChange={(eps) => set({ eps })}
            min={0.02}
            max={0.3}
            step={0.01}
          />
          <NumberField
            label="success probability $p$"
            value={state.p}
            onChange={(p) => set({ p })}
            min={0.05}
            max={0.95}
            step={0.05}
          />
        </>
      }
      readouts={[
        { label: '$n$ for Chebyshev $\\le 0.05$', value: formatNumber(nCheb) },
        { label: '$n$ for Hoeffding $\\le 0.05$', value: formatNumber(nHoeff) },
      ]}
    >
      <ResponsiveChart aspect={720 / 320} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
