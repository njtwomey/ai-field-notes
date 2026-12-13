import { useCallback, useMemo } from 'react'
import { cartesian, histogram, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { gaussPdf, normals } from '../_shared/sde'
import { linspace, toFlat } from 'omai-engine/tensor'

const N = 5000
const LO = -4
const HI = 6
const BINS = 50
const XS = toFlat(linspace(LO, HI, 201))

/**
 * Brownian paths on [0, 1] reweighted by Girsanov's likelihood ratio Z = exp(μW₁ − μ²/2). The weighted histogram of W₁
 * matches N(μ, 1), the law of Brownian motion with drift μ, although no path was simulated with a drift.
 */
export function Reweighting() {
  const tk = useTokens()
  const { values: state, set } = useParams({ mu: 1.5 })
  const w1 = useMemo(() => normals(N, 51), [])

  const { histWeights, ess, mean } = useMemo(() => {
    const m = state.mu
    const weights = w1.map((w) => Math.exp(m * w - (m * m) / 2))
    const total = weights.reduce((a, b) => a + b, 0)
    const width = (HI - LO) / BINS
    let s1 = 0
    let s2 = 0
    w1.forEach((w, i) => {
      s1 += weights[i] * w
      s2 += weights[i] ** 2
    })
    // Each sample's weight as a share of the total, over the bin width: the bars are the weighted density.
    return { histWeights: weights.map((z) => z / (total * width)), ess: total ** 2 / s2, mean: s1 / total }
  }, [state.mu, w1])

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          histogram(w1, {
            bins: BINS,
            range: [LO, HI],
            weights: histWeights,
            name: 'Brownian samples, weighted by $Z$',
            colour: tk.tab0,
          }),
          lines([
            {
              name: 'unweighted $W_1 \\sim \\mathcal{N}(0, 1)$',
              x: XS,
              y: XS.map((v) => gaussPdf(v, 0, 1)),
              colour: tk.muted,
              width: 1,
              opacity: 0.7,
            },
            {
              name: '$\\mathcal{N}(\\mu, 1)$: Brownian motion with drift $\\mu$',
              x: XS,
              y: XS.map((v) => gaussPdf(v, state.mu, 1)),
              colour: tk.fg,
              dash: 'dashed',
            },
          ]),
        ],
        { figure: fig, x: { label: '$W_1$', limits: [LO, HI] }, y: { label: 'density', limits: [0, 0.6] } },
      ),
    [w1, histWeights, state.mu, tk],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Changing the drift by reweighting paths"
      caption="5,000 values of $W_1$ from standard Brownian motion, each weighted by the Girsanov likelihood ratio $\exp(\mu W_1 - \mu^2/2)$. The weighted histogram is the law $\mathcal{N}(\mu, 1)$ of Brownian motion with drift $\mu$. The effective sample size shows the cost: as $\mu$ grows, a few paths that happened to drift the right way carry almost all the weight."
      controls={
        <NumberField
          label="drift $\mu$"
          value={state.mu}
          onChange={(v) => set({ mu: v })}
          min={-2}
          max={3}
          step={0.05}
        />
      }
      readouts={[
        { label: 'weighted mean of $W_1$', value: formatNumber(mean) },
        { label: 'effective sample size', value: formatNumber(ess) },
        { label: 'theory $N e^{-\\mu^2}$', value: formatNumber(N * Math.exp(-(state.mu ** 2))) },
      ]}
    >
      <ResponsiveChart aspect={720 / 300} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
