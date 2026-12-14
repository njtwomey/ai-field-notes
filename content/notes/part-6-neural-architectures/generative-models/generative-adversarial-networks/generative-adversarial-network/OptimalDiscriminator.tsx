import { useCallback, useMemo } from 'react'
import { band, cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { normal } from 'omai-engine/dists'
import { jensenShannonDivergence } from 'omai-engine/information'
import { item, linspace, mul, toFlat } from 'omai-engine/tensor'

/** Data N(0, 1) against a Gaussian generator N(m, s²); D* = p_data / (p_data + p_g) and JS on a fine grid. */
const X = toFlat(linspace(-6, 6, 481))
const DX = X[1] - X[0]
const P_DATA = toFlat(normal(0, 1).prob(X))
const ZEROS = X.map(() => 0)

export function OptimalDiscriminator() {
  const { values: state, set } = useParams({ m: 2, s: 0.6 })
  const t = useTokens()

  const view = useMemo(() => {
    const pg = toFlat(normal(state.m, state.s).prob(X))
    const d = X.map((_, i) => {
      const tot = P_DATA[i] + pg[i]
      return tot > 1e-300 ? P_DATA[i] / tot : 0.5
    })
    // JS between the two densities, as the divergence of their masses on the grid cells.
    const js = item(jensenShannonDivergence(mul(P_DATA, DX), mul(pg, DX)))
    return { pg, d, js }
  }, [state.m, state.s])

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          band([
            { name: '$p_{\\mathrm{data}}$', x: X, lower: ZEROS, upper: P_DATA, colour: t.tab0 },
            { name: '$p_g$ (generator)', x: X, lower: ZEROS, upper: view.pg, colour: t.tab1 },
          ]),
          lines([
            { name: '$p_{\\mathrm{data}}$', x: X, y: P_DATA, colour: t.tab0 },
            { name: '$p_g$ (generator)', x: X, y: view.pg, colour: t.tab1 },
            { name: 'optimal discriminator $D^*(x)$', x: X, y: view.d, colour: t.fg, width: 2.5 },
          ]),
        ],
        {
          figure: fig,
          x: { label: '$x$', limits: [-6, 6] },
          y: { label: 'density / probability', limits: [0, 1.05] },
        },
      ),
    [view, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The optimal discriminator and the Jensen–Shannon divergence"
      controls={
        <>
          <NumberField
            label="generator mean $m$"
            value={state.m}
            onChange={(v) => set({ m: v })}
            min={-3}
            max={3}
            step={0.05}
          />
          <NumberField
            label="generator std $s$"
            value={state.s}
            onChange={(v) => set({ s: v })}
            min={0.4}
            max={2}
            step={0.05}
          />
        </>
      }
      readouts={[
        { label: '$\\mathrm{JS}(p_{\\mathrm{data}}, p_g)$ (nats)', value: formatNumber(view.js) },
        { label: '$V(D^*, G) = 2\\,\\mathrm{JS} - \\log 4$', value: formatNumber(2 * view.js - Math.log(4)) },
      ]}
      caption="Data are $\mathcal{N}(0, 1)$ and the generator outputs $\mathcal{N}(m, s^2)$. For a fixed generator the best discriminator is $D^*(x) = p_{\mathrm{data}}(x) / (p_{\mathrm{data}}(x) + p_g(x))$. It is $1/2$ where the densities are equal and saturates at 0 or 1 where only one has mass. The GAN value at $D^*$ is $2\,\mathrm{JS} - \log 4$, which reaches its minimum $-\log 4 \approx -1.386$ only when $p_g = p_{\mathrm{data}}$."
    >
      <ResponsiveChart aspect={720 / 280} build={build} />
    </FigureFrame>
  )
}
