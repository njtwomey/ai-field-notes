import { useCallback, useMemo } from 'react'
import { band, cartesian, contours, heatmap, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  useHeldRange,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { fitRange } from 'omai-render/figure'
import { normal } from 'omai-engine/dists'
import { item, linspace, toFlat } from 'omai-engine/tensor'
import { expectedImprovement, probabilityOfImprovement } from 'omai-engine/tune'
import palette from '@design/palette.json'

const F_AXIS = toFlat(linspace(-2.5, 2.5, 401))
const MU_AXIS = toFlat(linspace(-0.5, 2, 101))
const SD_AXIS = toFlat(linspace(0.05, 1.5, 59))
const LEVELS = [0.02, 0.05, 0.1, 0.2, 0.4, 0.8]
const snap = (v: number) => Math.min(1.5, Math.max(-1, Number((Math.round(v / 0.05) * 0.05).toFixed(2))))

/**
 * Expected improvement for one candidate. Left: the posterior density of f(λ), the region below the incumbent (its mass
 * is PI) and the integrand (f* − ξ − f) p(f) (its area is EI). Right: EI over the candidate's mean and standard deviation.
 */
export function ImprovementGeometry() {
  const t = useTokens()
  const { values, set } = useParams({ mu: 0.4, sigma: 0.5, best: 0, xi: 0 })
  const { mu, sigma, best, xi } = values

  const density = useMemo(() => {
    const p = toFlat(normal(mu, sigma).prob(F_AXIS))
    const target = best - xi
    const below = F_AXIS.map((f, i) => (f <= target ? i : -1)).filter((i) => i >= 0)
    return {
      p,
      shadeX: below.map((i) => F_AXIS[i]),
      shadeY: below.map((i) => p[i]),
      integrand: below.map((i) => (target - F_AXIS[i]) * p[i]),
    }
  }, [mu, sigma, best, xi])

  const surface = useMemo(() => {
    const m = SD_AXIS.flatMap(() => MU_AXIS)
    const s = SD_AXIS.flatMap((v) => MU_AXIS.map(() => v))
    const ei = toFlat(expectedImprovement(m, s, best, xi))
    const z = SD_AXIS.map((_, i) => ei.slice(i * MU_AXIS.length, (i + 1) * MU_AXIS.length))
    return {
      image: heatmap(z, { x: MU_AXIS, y: SD_AXIS, ramp: palette.sequential, label: 'expected improvement' }),
      levels: contours(z, { x: MU_AXIS, y: SD_AXIS, levels: LEVELS, colour: t.muted, labels: false }),
    }
  }, [best, xi, t])

  const ei = item(expectedImprovement(mu, sigma, best, xi))
  const pi = item(probabilityOfImprovement(mu, sigma, best, xi))
  const exploit = (best - xi - mu) * pi
  const explore = ei - exploit
  const pRange = useHeldRange(fitRange([0, ...density.p], [0, 1], 0.05), 'density')

  const buildDensity = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          band([
            {
              name: 'posterior density p(f)',
              x: F_AXIS,
              lower: F_AXIS.map(() => 0),
              upper: density.p,
              colour: t.muted,
              opacity: 0.12,
            },
            ...(density.shadeX.length > 1
              ? [
                  {
                    name: 'mass below f* − ξ (PI)',
                    x: density.shadeX,
                    lower: density.shadeX.map(() => 0),
                    upper: density.shadeY,
                    colour: t.tab0,
                    opacity: 0.35,
                  },
                ]
              : []),
          ]),
          lines([
            { x: F_AXIS, y: density.p, colour: t.muted, width: 1, opacity: 0.7 },
            ...(density.shadeX.length > 1
              ? [
                  {
                    name: '(f* − ξ − f) p(f), area EI',
                    x: density.shadeX,
                    y: density.integrand,
                    colour: t.tab1,
                    width: 2,
                    dash: 'dashed' as const,
                  },
                ]
              : []),
          ]),
        ],
        {
          figure: fig,
          title: 'one candidate',
          x: { label: 'value of f(λ)', limits: [-2.5, 2.5] },
          y: { label: 'density / integrand', limits: pRange },
        },
      ),
    [density, pRange, t],
  )
  const buildSurface = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          surface.image,
          surface.levels,
          lines([{ name: 'μ = f*', x: [best, best], y: [0.05, 1.5], colour: t.muted, width: 1, dash: 'dashed' }]),
          points([{ name: 'the candidate', x: [mu], y: [sigma], colour: t.fg, size: 9 }]),
        ],
        {
          figure: fig,
          title: 'EI over (μ, σ)',
          x: { label: 'posterior mean μ', limits: [-0.5, 2] },
          y: { label: 'posterior sd σ', limits: [0.05, 1.5] },
        },
      ),
    [surface, best, mu, sigma, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="What expected improvement integrates"
      caption="Left: the posterior density of the candidate's value $f(\lambda) \sim \mathcal{N}(\mu, \sigma^2)$ (grey). The blue shaded mass below the incumbent (less the margin $\xi$) is the probability of improvement; the orange dashed curve is the improvement times the density, and its area is the expected improvement. Drag the vertical line $f^*$ to move the incumbent. Right: expected improvement over the candidate's mean and standard deviation, with grey contours of equal EI and the grey dashed line $\mu = f^*$; the ink dot is the candidate. The contours bend: along each one a worse mean is paid for by a wider spread, which is the exploration–exploitation trade-off in a single picture."
      controls={
        <>
          <NumberField
            label="posterior mean μ"
            value={mu}
            onChange={(v) => set({ mu: v })}
            min={-0.5}
            max={2}
            step={0.05}
          />
          <NumberField
            label="posterior sd σ"
            value={sigma}
            onChange={(v) => set({ sigma: v })}
            min={0.05}
            max={1.5}
            step={0.05}
          />
          <NumberField
            label="margin ξ"
            value={xi}
            onChange={(v) => set({ xi: v })}
            min={0}
            max={1}
            ladder={[0, 0.05, 0.1, 0.25]}
          />
        </>
      }
      readouts={[
        { label: 'z = (f* − ξ − μ)/σ', value: formatNumber((best - xi - mu) / sigma) },
        { label: 'PI = Φ(z)', value: formatNumber(pi) },
        { label: 'exploitation (f* − ξ − μ)Φ(z)', value: formatNumber(exploit) },
        { label: 'exploration σφ(z)', value: formatNumber(explore) },
        { label: 'EI', value: formatNumber(ei) },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          aspect={360 / 280}
          narrowAspect={1.2}
          build={buildDensity}
          overlay={
            <DraggableLine
              colour={t.tab2}
              axis="x"
              value={best}
              onChange={(v) => set({ best: snap(v) })}
              min={-1}
              max={1.5}
              step={0.05}
              label="f*"
            />
          }
        />
        <ResponsiveChart className="min-w-0" aspect={360 / 280} narrowAspect={1.2} build={buildSurface} />
      </div>
    </FigureFrame>
  )
}
