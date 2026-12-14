import { useCallback, useMemo, useState } from 'react'
import { band, cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { type Distribution, logNormal, normal } from 'omai-engine/dists'
import { pinball } from 'omai-engine/losses'
import { dot, item, linspace, toFlat } from 'omai-engine/tensor'

type Dist = 'gaussian' | 'lognormal'

const X_MIN = 0
const X_MAX = 45
const Y_GRID = toFlat(linspace(X_MIN, X_MAX, 901))
const Q_GRID = toFlat(linspace(2, 26, 121))
const DY = Y_GRID[1] - Y_GRID[0]

/** Two outcome distributions with median 10: Gaussian with sd 2, and log-normal with log-scale sd 0.4 (right-skewed). */
const DISTS: Record<Dist, Distribution> = {
  gaussian: normal(10, 2),
  lognormal: logNormal(Math.log(10), 0.4),
}
const DENSITIES: Record<Dist, number[]> = {
  gaussian: toFlat(DISTS.gaussian.prob(Y_GRID)),
  lognormal: toFlat(DISTS.lognormal.prob(Y_GRID)),
}
const DIST_OPTIONS: { value: Dist; label: string }[] = [
  { value: 'gaussian', label: 'Gaussian' },
  { value: 'lognormal', label: 'log-normal' },
]

/** Expected pinball loss E[rho_tau(Y - q)], by a Riemann sum of the loss against a density given on Y_GRID. */
const expectedLoss = (density: number[], tau: number, q: number) =>
  DY *
  item(
    dot(
      pinball(
        Y_GRID.map(() => q),
        Y_GRID,
        { tau, reduction: 'none' },
      ),
      density,
    ),
  )

/** A top that only grows (aifn `hold: 'union'` on an axis from 0). */
function useHeldTop(peak: number): number {
  const [held, setHeld] = useState(peak)
  if (peak > held) setHeld(peak)
  return Math.max(held, peak)
}

const snap = (v: number, step: number) => Number((Math.round(v / step) * step).toFixed(2))

export function PinballExplorer() {
  const t = useTokens()
  const { values, set } = useParams({ tau: 0.9, q: 10, dist: 'gaussian' as Dist })
  const { tau, q, dist } = values

  const d = DISTS[dist]
  const density = DENSITIES[dist]
  const curve = useMemo(() => Q_GRID.map((qq) => expectedLoss(density, tau, qq)), [density, tau])
  const best = item(d.ppf(tau))
  const lossAtQ = expectedLoss(density, tau, q)
  const lossAtBest = expectedLoss(density, tau, best)
  const below = useMemo(() => {
    const idx = Y_GRID.flatMap((y, i) => (y <= q ? [i] : []))
    return { x: idx.map((i) => Y_GRID[i]), y: idx.map((i) => density[i]) }
  }, [density, q])

  const lossTop = useHeldTop(Math.max(...curve))
  const densityTop = useHeldTop(Math.max(...density))
  const buildLoss = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'expected pinball loss', x: Q_GRID, y: curve, colour: t.tab0, width: 2 }]),
          points([{ name: 'minimum: the $\\tau$-quantile', x: [best], y: [lossAtBest], colour: t.fg, size: 9 }]),
        ],
        {
          figure: fig,
          x: { label: 'forecast $q$', limits: [2, 26] },
          y: { label: 'expected loss', limits: [0, lossTop * 1.05] },
        },
      ),
    [curve, best, lossAtBest, t, lossTop],
  )
  const buildDensity = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'density of $Y$', x: Y_GRID, y: density, colour: t.tab1, width: 2 }]),
          band([
            {
              name: 'P(Y ≤ q)',
              x: below.x,
              lower: below.x.map(() => 0),
              upper: below.y,
              colour: t.tab1,
              opacity: 0.25,
            },
          ]),
        ],
        { figure: fig, x: { label: '$y$', limits: [2, 26] }, y: { label: 'density', limits: [0, densityTop * 1.05] } },
      ),
    [density, below, t, densityTop],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The pinball loss is minimised at the quantile"
      caption="The outcome $Y$ has the distribution in the lower panel (both choices have median 10). The upper panel shows the expected pinball loss of a forecast $q$ at level $\tau$. Drag the vertical line or use the slider to move $q$. The loss is lowest where the shaded probability below $q$ equals $\tau$, that is, at the $\tau$-quantile of $Y$ (ink point). For the skewed distribution the quantiles above the median lie further out than below it."
      controls={
        <>
          <NumberField
            label="quantile level $\tau$"
            value={tau}
            onChange={(v) => set({ tau: v })}
            min={0.05}
            max={0.95}
            step={0.05}
            format={(v) => v.toFixed(2)}
          />
          <NumberField
            label="forecast $q$"
            value={q}
            onChange={(v) => set({ q: v })}
            min={2}
            max={26}
            step={0.1}
            format={(v) => v.toFixed(1)}
          />
          <Choice label="outcome distribution" value={dist} options={DIST_OPTIONS} onChange={(v) => set({ dist: v })} />
        </>
      }
      readouts={[
        { label: 'P(Y ≤ q)', value: formatNumber(item(d.cdf(q))) },
        { label: 'expected loss at q', value: formatNumber(lossAtQ) },
        { label: 'τ-quantile', value: formatNumber(best) },
        { label: 'expected loss at the quantile', value: formatNumber(lossAtBest) },
      ]}
    >
      <div className="space-y-4">
        <ResponsiveChart
          aspect={720 / 220}
          narrowAspect={1.8}
          build={buildLoss}
          overlay={
            <DraggableLine
              colour={t.tab2}
              axis="x"
              value={q}
              onChange={(v) => set({ q: snap(Math.min(26, Math.max(2, v)), 0.1) })}
              min={2}
              max={26}
              step={0.1}
              label="q"
            />
          }
        />
        <ResponsiveChart aspect={720 / 160} narrowAspect={2.4} build={buildDensity} />
      </div>
    </FigureFrame>
  )
}
