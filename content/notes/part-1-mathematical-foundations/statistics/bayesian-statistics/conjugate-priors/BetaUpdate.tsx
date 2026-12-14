import { useCallback, useMemo } from 'react'
import { band, cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { betaPdf, betaQuantile } from '../_shared/beta'
import { linspace, toFlat } from 'omai-engine/tensor'

const GRID = toFlat(linspace(0.001, 0.999, 400))

/**
 * Beta prior with mean m and strength κ = a + b, updated by k successes in n trials. The posterior is
 * Beta(a + k, b + n − k); its mean is a weighted average of the prior mean and k/n with weight n/(κ + n) on the data.
 */
export function BetaUpdate() {
  const tk = useTokens()
  const { values: state, set } = useParams({ m: 0.3, kappa: 10, n: 20, rate: 0.7 })
  const { m, kappa, n, rate } = state

  const r = useMemo(() => {
    const k = Math.round(rate * n)
    const a = m * kappa
    const b = (1 - m) * kappa
    const a1 = a + k
    const b1 = b + n - k
    const lo = betaQuantile(0.025, a1, b1)
    const hi = betaQuantile(0.975, a1, b1)
    const prior = GRID.map((x) => betaPdf(x, a, b))
    // The likelihood θ^k (1 − θ)^(n − k), normalised to unit area so that it shares the density axis.
    const like = n > 0 ? GRID.map((x) => betaPdf(x, k + 1, n - k + 1)) : GRID.map(() => 1)
    const post = GRID.map((x) => betaPdf(x, a1, b1))
    const inside = GRID.map((x, i) => (x >= lo && x <= hi ? post[i] : NaN))
    const cap = Math.min(Math.max(...post, ...like) * 1.08, 40)
    const layers = [
      band([
        {
          name: '95% credible interval',
          x: GRID,
          lower: GRID.map(() => 0),
          upper: inside,
          colour: tk.tab2,
          opacity: 0.25,
        },
      ]),
      lines([
        { name: 'prior', x: GRID, y: prior, colour: tk.tab0, dash: 'dashed' },
        { name: 'likelihood (normalised)', x: GRID, y: like, colour: tk.tab1 },
        { name: 'posterior', x: GRID, y: post, colour: tk.tab2 },
      ]),
    ]
    return { k, a1, b1, lo, hi, layers, cap, mean: a1 / (a1 + b1), w: n / (kappa + n) }
  }, [m, kappa, n, rate, tk])

  const build = useCallback(
    (fig: Figure) =>
      cartesian(r.layers, {
        figure: fig,
        x: { label: 'success probability θ', limits: [0, 1] },
        y: { label: 'density', limits: [0, r.cap] },
      }),
    [r],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Beta–Binomial updating"
      caption="A Beta prior (dashed) with mean $m$ and strength $\kappa = a + b$ (pseudo-observations), updated with $k$ successes in $n$ trials. The posterior $\mathrm{Beta}(a + k, b + n - k)$ sits between the prior and the likelihood; its mean gives weight $n/(\kappa + n)$ to the data. The shaded band is the central 95% credible interval. A strong prior needs many trials to move; with $n$ much larger than $\kappa$ the prior hardly matters."
      controls={
        <>
          <NumberField
            label="prior mean m"
            value={m}
            onChange={(v) => set({ m: v })}
            min={0.05}
            max={0.95}
            step={0.05}
          />
          <NumberField
            label="prior strength κ = a + b"
            value={kappa}
            onChange={(v) => set({ kappa: v })}
            min={1}
            max={100}
            integer
            ladder={[1, 2, 10, 50, 100]}
          />
          <NumberField
            label="trials n"
            value={n}
            onChange={(v) => set({ n: v })}
            min={0}
            max={200}
            integer
            ladder={[0, 5, 20, 100, 200]}
          />
          <NumberField
            label="observed success rate k/n"
            value={rate}
            onChange={(v) => set({ rate: v })}
            min={0}
            max={1}
            step={0.01}
          />
        </>
      }
      readouts={[
        { label: 'successes k', value: `${r.k} of ${n}` },
        { label: 'posterior', value: `Beta(${formatNumber(r.a1)}, ${formatNumber(r.b1)})` },
        { label: 'posterior mean', value: formatNumber(r.mean) },
        { label: '95% interval', value: `[${formatNumber(r.lo)}, ${formatNumber(r.hi)}]` },
        { label: 'weight on data n/(κ + n)', value: formatNumber(r.w) },
      ]}
    >
      <ResponsiveChart aspect={720 / 300} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
