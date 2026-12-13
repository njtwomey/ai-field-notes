import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { normal } from 'omai-engine/dists'
import { linspace, toFlat } from 'omai-engine/tensor'

/**
 * A one-dimensional linear-Gaussian VAE with everything in closed form: prior p(z) = N(0, 1), decoder
 * p(x | z) = N(W z, S²), and for each x the encoder that maximises E_q[log p(x | z)] − β KL(q ‖ p).
 * That maximiser is q(z | x) ∝ p(z) p(x | z)^{1/β}, a Gaussian with precision 1 + W²/(β S²).
 */
const W = 2
const S = 0.5
const XS = [-3, -1.5, 0, 1.5, 3]
const Z = toFlat(linspace(-3.5, 3.5, 281))
const LOG_2PI = Math.log(2 * Math.PI)
const LOG_BETA: [number, number] = [-1, 1.5]
const PRIOR = toFlat(normal(0, 1).prob(Z))

function encoder(x: number, beta: number) {
  const precision = 1 + (W * W) / (beta * S * S)
  const v = 1 / precision
  const m = ((W * x) / (beta * S * S)) * v
  const rate = 0.5 * (m * m + v - 1 - Math.log(v))
  const distortion = ((x - W * m) ** 2 + W * W * v) / (2 * S * S) + 0.5 * (LOG_2PI + Math.log(S * S))
  return { m, v, rate, distortion }
}

/** The largest value seen so far (a held axis): the axis grows with the peak and never shrinks. */
function useHeldTop(peak: number) {
  const [held, setHeld] = useState(peak)
  if (peak > held) setHeld(peak)
  return Math.max(held, peak)
}

export function LatentPosteriors({ initialLogBeta = 0 }: { initialLogBeta?: number }) {
  const tokens = useTokens()
  const { values, set } = useParams({ logBeta: initialLogBeta })
  const beta = 10 ** values.logBeta

  const view = useMemo(() => {
    const encs = XS.map((x) => encoder(x, beta))
    const curves = encs.map((e, i) => ({
      name: `$q(z \\mid x = ${XS[i]})$`,
      y: toFlat(normal(e.m, Math.sqrt(e.v)).prob(Z)),
    }))
    const mean = (f: (e: (typeof encs)[number]) => number) => encs.reduce((s, e) => s + f(e), 0) / encs.length
    const rate = mean((e) => e.rate)
    const distortion = mean((e) => e.distortion)
    const evidence = XS.reduce((s, x) => s - 0.5 * (LOG_2PI + Math.log(W * W + S * S) + (x * x) / (W * W + S * S)), 0)
    const peak = Math.max(...PRIOR, ...curves.flatMap((c) => c.y))
    return { curves, rate, distortion, elbo: -distortion - rate, logEvidence: evidence / XS.length, peak }
  }, [beta])
  const top = useHeldTop(view.peak)

  const build = useCallback(
    (fig: Figure) => {
      const colours = [tokens.tab0, tokens.tab1, tokens.tab2, tokens.tab3, tokens.tab4]
      return cartesian(
        [
          lines([
            { name: 'prior $p(z)$', x: Z, y: PRIOR, colour: tokens.fg, dash: 'dashed' },
            ...view.curves.map((c, i) => ({ name: c.name, x: Z, y: c.y, colour: colours[i] })),
          ]),
        ],
        {
          figure: fig,
          x: { label: 'latent $z$', limits: [-3.5, 3.5] },
          y: { label: 'density', limits: [0, top * 1.05] },
        },
      )
    },
    [view, top, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Encoder distributions and the rate–distortion trade-off"
      caption="A one-dimensional VAE with prior $\mathcal{N}(0, 1)$ and a fixed linear decoder $p(x \mid z) = \mathcal{N}(2z, 0.5^2)$. Each coloured curve is the optimal encoder $q(z \mid x)$ for one data point when the KL term has weight $\beta$. At $\beta = 1$ each $q$ is the exact posterior and the ELBO equals $\log p(x)$. Small $\beta$ gives narrow, well-separated codes (high rate, low distortion); large $\beta$ pulls every $q$ towards the prior."
      controls={
        <NumberField
          label="KL weight $\beta$"
          value={beta}
          onChange={(v) =>
            set({ logBeta: Math.min(LOG_BETA[1], Math.max(LOG_BETA[0], Math.round(Math.log10(v) / 0.05) * 0.05)) })
          }
          min={10 ** LOG_BETA[0]}
          max={10 ** LOG_BETA[1]}
          log
          format={(v) => formatNumber(v)}
        />
      }
      readouts={[
        { label: 'rate: mean $\\mathrm{KL}(q \\,\\|\\, p)$ (nats)', value: formatNumber(view.rate) },
        { label: 'distortion: mean $-\\mathbb{E}_q \\log p(x \\mid z)$', value: formatNumber(view.distortion) },
        { label: 'mean ELBO', value: formatNumber(view.elbo) },
        { label: 'mean $\\log p(x)$', value: formatNumber(view.logEvidence) },
      ]}
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
