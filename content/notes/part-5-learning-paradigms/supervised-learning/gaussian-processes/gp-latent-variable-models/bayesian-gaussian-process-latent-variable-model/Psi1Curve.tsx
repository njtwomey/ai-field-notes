import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Generator } from 'omai-engine/random'
import { item, linspace, toFlat } from 'omai-engine/tensor'

const GRID = toFlat(linspace(-4, 4, 161))
const MC_AT = toFlat(linspace(-3.5, 3.5, 15))
const DRAWS = 400
/** Fixed standard normals, so the Monte Carlo dots move smoothly as S changes. */
const NORMALS = (() => {
  const g = new Generator(5)
  return MC_AT.map(() => Array.from({ length: DRAWS }, () => item(g.normal([]))))
})()
const X_RANGE: [number, number] = [-4, 4]
const Y_RANGE: [number, number] = [0, 1.05]
const ALPHA_RANGE: [number, number] = [-2, 1]

/** ψ₁ for one latent dimension: the squared exponential kernel averaged over x ~ N(μ, S), against μ − z. */
export function Psi1Curve() {
  const t = useTokens()
  const { values: state, set } = useParams({ logAlpha: 0, variance: 0.5 })
  const alpha = 10 ** state.logAlpha
  const S = state.variance

  const curves = useMemo(() => {
    const kernel = GRID.map((d) => Math.exp(-0.5 * alpha * d * d))
    const psi = GRID.map((d) => Math.exp((-0.5 * alpha * d * d) / (alpha * S + 1)) / Math.sqrt(alpha * S + 1))
    const mc = MC_AT.map(
      (mu, i) => NORMALS[i].reduce((s, e) => s + Math.exp(-0.5 * alpha * (mu + Math.sqrt(S) * e) ** 2), 0) / DRAWS,
    )
    return { kernel, psi, mc }
  }, [alpha, S])

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'kernel $k(\\mu, z)$, $S = 0$', x: GRID, y: curves.kernel, colour: t.tab0, dash: 'dashed' },
            {
              name: '$\\psi_1 = \\mathbb{E}[k(x, z)]$, $x \\sim \\mathcal{N}(\\mu, S)$',
              x: GRID,
              y: curves.psi,
              colour: t.tab1,
            },
          ]),
          points([{ name: `Monte Carlo, ${DRAWS} draws`, x: MC_AT, y: curves.mc, colour: t.tab2 }]),
        ],
        { figure: fig, x: { label: '$\\mu - z$', limits: X_RANGE }, y: { label: 'covariance', limits: Y_RANGE } },
      ),
    [curves, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The kernel averaged over an uncertain input"
      caption="One latent dimension, $\sigma_f = 1$, inducing input $z$ at 0. The dashed curve is the kernel between a fixed input $\mu$ and $z$. The solid curve is $\psi_1$, the kernel averaged over $x \sim \mathcal{N}(\mu, S)$, in closed form; the dots are Monte Carlo averages that check it. Uncertainty in $x$ lowers the peak by $\sqrt{\alpha S + 1}$ and widens the curve by the same factor. As $\alpha \to 0$ both curves flatten to 1 whatever $S$ is: the dimension no longer affects the kernel, and the bound is best served by setting $q(x)$ to the prior."
      controls={
        <>
          <NumberField
            label="inverse squared length-scale $\alpha$"
            value={alpha}
            onChange={(v) =>
              set({
                logAlpha: Math.min(ALPHA_RANGE[1], Math.max(ALPHA_RANGE[0], Math.round(Math.log10(v) * 100) / 100)),
              })
            }
            min={10 ** ALPHA_RANGE[0]}
            max={10 ** ALPHA_RANGE[1]}
            log
          />
          <NumberField
            label="variational variance $S$"
            value={S}
            onChange={(variance) => set({ variance })}
            min={0}
            max={3}
            step={0.01}
          />
        </>
      }
      readouts={[
        { label: 'peak $\\psi_1 = 1/\\sqrt{\\alpha S + 1}$', value: formatNumber(1 / Math.sqrt(alpha * S + 1)) },
        {
          label: 'effective length-scale $\\sqrt{(\\alpha S + 1)/\\alpha}$',
          value: formatNumber(Math.sqrt((alpha * S + 1) / alpha)),
        },
      ]}
    >
      <ResponsiveChart aspect={720 / 340} narrowAspect={1.3} build={build} />
    </FigureFrame>
  )
}
