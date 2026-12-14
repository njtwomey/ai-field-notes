import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { jensenShannonDivergence } from 'omai-engine/information'
import { ndtr, normalPdf } from 'omai-engine/numerics/special'
import { item, linspace, toFlat } from 'omai-engine/tensor'

const MU_MAX = 5
const MU_GRID = toFlat(linspace(0, MU_MAX, 101))
const X_GRID = toFlat(linspace(-6, MU_MAX + 6, 601))

const DX = X_GRID[1] - X_GRID[0]
const P_GRID_DENSITY = toFlat(normalPdf(X_GRID))
const qGridDensity = (mu: number) => toFlat(normalPdf(X_GRID.map((x) => x - mu)))
/**
 * Jensen–Shannon divergence in nats between N(0, 1) and N(μ, 1): the densities on a fine grid, weighted by the spacing
 * (a Riemann sum of the integral), one row per μ.
 */
const jensenShannonRows = (mus: number[]): number[] =>
  toFlat(
    jensenShannonDivergence(
      mus.map(() => P_GRID_DENSITY),
      mus.map(qGridDensity),
      { normalise: false },
    ),
  ).map((v) => v * DX)
const jensenShannon = (mu: number) => jensenShannonRows([mu])[0] ?? 0

// Closed forms for two unit-variance Gaussians a distance μ apart.
const kl = (mu: number) => (mu * mu) / 2
const totalVariation = (mu: number) => 2 * item(ndtr(mu / 2)) - 1
const hellingerSq = (mu: number) => 1 - Math.exp((-mu * mu) / 8)
const JS_CURVE = jensenShannonRows(MU_GRID)

const KL_CURVE = MU_GRID.map(kl)
const TV_CURVE = MU_GRID.map(totalVariation)
const HELLINGER_CURVE = MU_GRID.map(hellingerSq)
const XS = X_GRID.filter((_, i) => i % 3 === 0)
const P_DENSITY = toFlat(normalPdf(XS))

/**
 * Divergences between N(0, 1) and N(μ, 1) as the second distribution moves away. KL grows without bound; Jensen–Shannon
 * saturates at log 2, and total variation and squared Hellinger at 1, once the distributions stop overlapping.
 */
export function DivergenceGrowth() {
  const { values, set } = useParams({ mu: 1.5 })
  const tokens = useTokens()
  const { mu } = values
  // μ is a location on both charts' horizontal axes, so dragging it moves q.
  const setMu = (v: number) => set({ mu: v })
  const js = jensenShannon(mu)

  const densities = useMemo(() => {
    const q = toFlat(normalPdf(XS.map((x) => x - mu)))
    return { q, m: q.map((v, i) => 0.5 * (P_DENSITY[i] + v)) }
  }, [mu])

  const buildDensities = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'p = N(0, 1)', x: XS, y: P_DENSITY, colour: tokens.tab0 },
            { name: 'q = N(μ, 1)', x: XS, y: densities.q, colour: tokens.tab1 },
            {
              name: 'mixture m = (p + q)/2',
              x: XS,
              y: densities.m,
              colour: tokens.muted,
              width: 1,
              opacity: 0.7,
              dash: 'dashed',
            },
          ]),
        ],
        { figure: fig, x: { label: 'x', limits: [-4, MU_MAX + 4] }, y: { label: 'density', limits: [0, 0.45] } },
      ),
    [densities, tokens],
  )
  const buildCurves = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'KL(p ‖ q)', x: MU_GRID, y: KL_CURVE, colour: tokens.tab0 },
            { name: 'Jensen–Shannon', x: MU_GRID, y: JS_CURVE, colour: tokens.tab1 },
            { name: 'total variation', x: MU_GRID, y: TV_CURVE, colour: tokens.tab2 },
            { name: 'squared Hellinger', x: MU_GRID, y: HELLINGER_CURVE, colour: tokens.tab3 },
            {
              name: 'log 2',
              x: [0, MU_MAX],
              y: [Math.LN2, Math.LN2],
              colour: tokens.muted,
              width: 1,
              opacity: 0.7,
              dash: 'dashed',
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'separation μ', limits: [0, MU_MAX] },
          y: { label: 'divergence', limits: [0, 2.5] },
        },
      ),
    [tokens],
  )
  const handle = (
    <DraggableLine
      colour={tokens.tab4}
      axis="x"
      value={mu}
      onChange={setMu}
      min={0}
      max={MU_MAX}
      step={0.05}
      label="μ"
    />
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Bounded and unbounded divergences"
      caption="$p = \mathcal{N}(0, 1)$ is fixed and $q = \mathcal{N}(\mu, 1)$ moves away from it. Left: the two densities and their mixture $m$ (grey), which the Jensen–Shannon divergence compares both against. Right: four divergences against $\mu$. KL grows as $\mu^2/2$ without limit. Jensen–Shannon levels off at $\log 2 \approx 0.693$ nats, and total variation and squared Hellinger at 1, once the densities no longer overlap. Drag $\mu$ on either chart."
      controls={<NumberField label="separation μ" value={mu} onChange={setMu} min={0} max={MU_MAX} step={0.05} />}
      readouts={[
        { label: 'KL', value: formatNumber(kl(mu)) },
        { label: 'Jensen–Shannon', value: formatNumber(js) },
        { label: 'total variation', value: formatNumber(totalVariation(mu)) },
        { label: 'squared Hellinger', value: formatNumber(hellingerSq(mu)) },
        { label: 'χ²', value: formatNumber(Math.expm1(mu * mu)) },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart aspect={1.2} narrowAspect={1.5} build={buildDensities} overlay={handle} />
        <ResponsiveChart aspect={1.2} narrowAspect={1.5} build={buildCurves} overlay={handle} />
      </div>
    </FigureFrame>
  )
}
