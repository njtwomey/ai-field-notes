import { useCallback, useMemo } from 'react'
import { cartesian, contours, heatmap, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import palette from '@design/palette.json'
import { lagrangePoints, linspace, potentialGrid, ROUTH_MU } from './restricted'

const XS = linspace(-1.6, 1.6, 241)
const YS = linspace(-1.3, 1.3, 197)

export function EffectivePotential() {
  const t = useTokens()
  const { values, set } = useParams({ mu: 0.01 })
  const { mu } = values

  const lagrange = useMemo(() => lagrangePoints(mu), [mu])
  const [l1, l2, l3, l4] = lagrange
  // Colour 2Ω from its lowest value (at L4 and L5) to a little above its value at L1; higher values are capped.
  const cap = l1.C + 0.4
  const grid = useMemo(() => potentialGrid(mu, XS, YS, cap), [mu, cap])
  const levels = useMemo(() => [l1.C, l2.C, l3.C].sort((a, b) => a - b), [l1.C, l2.C, l3.C])

  const surface = useMemo(
    () =>
      heatmap(grid, {
        x: XS,
        y: YS,
        ramp: palette.sequential,
        range: [l4.C - 0.05, cap],
        label: '$2\\Omega$',
        opacity: 0.75,
      }),
    [grid, l4.C, cap],
  )

  const stable = 27 * mu * (1 - mu) < 1

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          surface,
          contours(grid, { x: XS, y: YS, levels, colour: t.fg, labels: false }),
          points([
            { name: 'masses', x: [-mu, 1 - mu], y: [0, 0], labels: ['$m_1$', '$m_2$'], size: 12, colour: t.muted },
            {
              name: 'Lagrange points',
              x: lagrange.map((p) => p.x),
              y: lagrange.map((p) => p.y),
              labels: lagrange.map((p) => p.name),
              colour: t.fg,
              symbol: 'diamond',
              size: 10,
            },
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: '$x$ (rotating frame)', limits: [-1.6, 1.6] },
          y: { label: '$y$', limits: [-1.3, 1.3] },
        },
      ),
    [surface, grid, levels, mu, lagrange, t],
  )

  return (
    <FigureFrame
      title="Effective potential and the five Lagrange points"
      width="fill"
      height="auto"
      controls={
        <NumberField
          label="mass ratio $\mu = m_2 / (m_1 + m_2)$"
          value={mu}
          onChange={(v) => set({ mu: v })}
          min={0.001}
          max={0.5}
          step={0.001}
        />
      }
      caption="Colour: $2\Omega(x, y)$ in the frame rotating with the two masses ($m_1$ at $(-\mu, 0)$, $m_2$ at $(1 - \mu, 0)$, separation 1, $G = 1$, total mass 1), capped above its value at L1. Contours: the levels of $2\Omega$ through L1, L2 and L3, which are the zero-velocity curves of a particle whose Jacobi constant equals the value at that point. L1, L2 and L3 sit on the axis where $\partial\Omega/\partial x = 0$, found by Brent's method; L4 and L5 sit at the apexes of the two equilateral triangles on the line between the masses. Slide the mass ratio: L1 and L2 close in on $m_2$ as $\mu$ falls, at a distance near the Hill radius $(\mu/3)^{1/3}$."
      readouts={[
        { label: 'L1, L2, L3 at $x$', value: [l1.x, l2.x, l3.x].map((v) => v.toFixed(4)).join(', ') },
        { label: '$2\\Omega$ at L1, L2, L3, L4', value: [l1.C, l2.C, l3.C, l4.C].map((v) => v.toFixed(4)).join(', ') },
        { label: 'Hill radius $(\\mu/3)^{1/3}$', value: formatNumber(Math.cbrt(mu / 3)) },
        {
          label: '$27\\mu(1 - \\mu)$',
          value: `${formatNumber(27 * mu * (1 - mu))}: L4, L5 ${stable ? 'stable' : 'unstable'} (μ ${stable ? '<' : '>'} ${ROUTH_MU.toFixed(4)})`,
        },
      ]}
    >
      <ResponsiveChart aspect={1.35} narrowAspect={1.1} build={build} />
    </FigureFrame>
  )
}
