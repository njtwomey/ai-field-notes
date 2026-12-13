import { useCallback, useMemo } from 'react'
import { cartesian, histogram, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { compoundParameters, tweedieLaw } from '../_shared/tweedie'

const MU_GRID = Array.from({ length: 60 }, (_, i) => 0.1 * 100 ** (i / 59))
const POWERS = [0, 1, 2, 3]

/** The Tweedie law with an atom at zero, and the power-variance family V(μ) = μ^p. */
export function TweedieLaw() {
  const t = useTokens()
  const { values, set } = useParams({ mu: 1, phi: 1, p: 1.5 })
  const { mu, phi, p } = values
  const yMax = useMemo(() => mu + 4 * Math.sqrt(phi * mu ** p), [mu, phi, p])
  const grid = useMemo(() => Array.from({ length: 160 }, (_, i) => (yMax * (i + 0.5)) / 160), [yMax])
  const law = useMemo(() => tweedieLaw(mu, phi, p, grid), [mu, phi, p, grid])
  const compound = compoundParameters(mu, phi, p)
  const top = Math.max(law.atom, ...law.density) * 1.1

  const buildLaw = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          histogram([0], {
            bins: [-yMax / 60, yMax / 60],
            weights: [law.atom / (yMax / 30)],
            name: `$P(Y = 0)$ = ${formatNumber(law.atom, { digits: 3 })} (bar area)`,
            colour: t.tab1,
            opacity: 0.8,
          }),
          lines([{ name: 'density for $y > 0$', x: grid, y: law.density, colour: t.tab0, width: 2.5, area: 0.15 }]),
          lines([{ name: 'mean $\\mu$', x: [mu, mu], y: [0, top], colour: t.fg, dash: 'dashed' }]),
        ],
        {
          figure: fig,
          x: { label: 'response $y$', limits: [-yMax / 40, yMax] },
          y: { label: 'density', limits: [0, Math.max(top, law.atom / (yMax / 30)) * 1.05] },
        },
      ),
    [law, grid, mu, yMax, top, t],
  )

  const buildVariance = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            ...POWERS.map((q, i) => ({
              name: `$p$ = ${q}`,
              x: MU_GRID,
              y: MU_GRID.map((m) => phi * m ** q),
              colour: [t.muted, t.tab2, t.tab3, t.tab4][i],
              width: 1.5,
            })),
            {
              name: `$p$ = ${formatNumber(p, { digits: 3 })}`,
              x: MU_GRID,
              y: MU_GRID.map((m) => phi * m ** p),
              colour: t.tab0,
              width: 3,
            },
          ]),
          points([{ x: [mu], y: [phi * mu ** p], colour: t.fg, symbol: 'diamond', size: 11 }]),
        ],
        {
          figure: fig,
          x: { label: 'mean $\\mu$', scale: 'log', limits: [0.1, 10] },
          y: { label: 'variance $\\phi \\mu^p$', scale: 'log', limits: [phi * 1e-3, phi * 1e3] },
        },
      ),
    [phi, p, mu, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The Tweedie family"
      caption="Left: the Tweedie law with mean $\mu$, dispersion $\phi$ and power $1 < p < 2$, a compound Poisson–gamma sum. The bar at zero has area $P(Y = 0) = e^{-\lambda}$ and the curve is the density of the positive part (both from the engine's series evaluation). Right: the variance function $\phi \mu^p$ on log–log axes, a line of slope $p$; $p = 0$ is the Gaussian, 1 the Poisson, 2 the gamma and 3 the inverse Gaussian. Raising $p$ moves mass to zero and to the right tail at a fixed mean."
      controls={
        <>
          <NumberField
            label="mean $\mu$"
            value={mu}
            onChange={(v) => set({ mu: v })}
            min={0.1}
            max={10}
            step={0.1}
            ladder={[0.5, 1, 3]}
          />
          <NumberField
            label="dispersion $\phi$"
            value={phi}
            onChange={(v) => set({ phi: v })}
            min={0.1}
            max={5}
            step={0.1}
            ladder={[0.5, 1, 2]}
          />
          <NumberField
            label="power $p$"
            value={p}
            onChange={(v) => set({ p: v })}
            min={1.05}
            max={1.95}
            step={0.05}
            ladder={[1.1, 1.5, 1.9]}
          />
        </>
      }
      readouts={[
        {
          label: 'expected claims $\\lambda = \\mu^{2-p}/(\\phi(2-p))$',
          value: formatNumber(compound.lambda, { digits: 3 }),
        },
        { label: 'claim-size shape $(2-p)/(p-1)$', value: formatNumber(compound.shape, { digits: 3 }) },
        { label: 'claim-size mean $\\mu/\\lambda$', value: formatNumber(mu / compound.lambda, { digits: 3 }) },
        { label: '$P(Y = 0) = e^{-\\lambda}$', value: formatNumber(law.atom, { digits: 3 }) },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={360 / 280} build={buildLaw} />
        <ResponsiveChart className="min-w-0" aspect={360 / 280} build={buildVariance} />
      </div>
    </FigureFrame>
  )
}
