import { useCallback, useMemo } from 'react'
import { cartesian, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, Select, useParams, useTokens } from 'omai-render/react'
import { ksgMutualInformation } from 'omai-engine/information'
import { Generator, keyFromPath } from 'omai-engine/random'
import { distanceCorrelation, pearson, spearman } from 'omai-engine/stats'
import { toFlat } from 'omai-engine/tensor'

const N = 200

/** Two decimals, without a negative zero. */
const fmt = (v: number) => (Math.abs(v) < 0.005 ? 0 : v).toFixed(2)

type GeometryOption = 'linear' | 'parabolic' | 'circular' | 'sinusoidal'

const GEOMETRY_OPTIONS: { value: GeometryOption; label: string }[] = [
  { value: 'linear', label: 'Linear Monotone ($Y = X$)' },
  { value: 'parabolic', label: 'Parabolic Symmetry ($Y = X^2 - 1.5$, Pearson = 0)' },
  { value: 'circular', label: 'Circular Manifold ($X^2 + Y^2 = 1.6^2$)' },
  { value: 'sinusoidal', label: 'Sinusoidal Wave ($Y = 1.8 \\cos(\\pi X)$)' },
]

export function DependenceMeasuresVisualizer() {
  const { values: state, set } = useParams({ geometry: 'parabolic' as GeometryOption, noise: 0.2 })

  const { geometry, noise } = state

  const results = useMemo(() => {
    // N evenly spaced points on the chosen relationship plus Gaussian noise of the chosen standard deviation (seeded)
    const g = new Generator(
      keyFromPath(
        11,
        GEOMETRY_OPTIONS.findIndex((o) => o.value === geometry),
      ),
    )
    const u = Array.from({ length: N }, (_, i) => (i + 0.5) / N)
    const e = Array.from(toFlat(g.normal([N], 0, noise)))
    const x: number[] = []
    const y: number[] = []
    for (let i = 0; i < N; i++) {
      if (geometry === 'circular') {
        const angle = 2 * Math.PI * u[i]
        const r = 1.6 + e[i] / 2
        x.push(r * Math.cos(angle))
        y.push(r * Math.sin(angle))
      } else {
        const xi = -2 + 4 * u[i]
        x.push(xi)
        y.push(
          (geometry === 'linear' ? xi : geometry === 'parabolic' ? xi * xi - 1.5 : 1.8 * Math.cos(Math.PI * xi)) + e[i],
        )
      }
    }
    return {
      x,
      y,
      pearson: pearson(x, y).statistic,
      spearman: spearman(x, y).statistic,
      dcor: distanceCorrelation(x, y).value,
      mi: Math.max(0, ksgMutualInformation(x, y)),
    }
  }, [geometry, noise])

  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian([points([{ name: 'Bivariate Observations', x: results.x, y: results.y, colour: t.tab0, size: 5 }])], {
        figure: fig,
        title: 'Joint Distribution Geometry',
        x: { label: 'Feature Variable $X$', limits: [-3.0, 3.0] },
        y: { label: 'Feature Variable $Y$', limits: [-3.5, 3.5] },
      }),
    [results, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Bivariate Dependence Measures: Linear vs Non-Linear Sensitivity"
      caption="Two hundred points (blue), evenly spaced along one of four relationships between $X$ and $Y$, chosen with the selector, with Gaussian noise whose standard deviation the noise field sets. The readouts are computed from the points: Pearson's $r$, Spearman's $\rho$, the distance correlation (dCor) and the mutual information (MI, the Kraskov-Stögbauer-Grassberger nearest-neighbour estimate). On the line all four are high. On the parabola, the circle and the cosine wave, Pearson's and Spearman's correlations are near zero, because none of these relationships is monotone, while distance correlation and mutual information stay well above zero; more noise lowers them all."
      controls={
        <>
          <Select
            label="bivariate relationship geometry"
            value={state.geometry}
            options={GEOMETRY_OPTIONS}
            onChange={(v) => set({ geometry: v })}
          />
          <NumberField
            label="noise standard deviation"
            value={state.noise}
            onChange={(v) => set({ noise: v })}
            min={0.05}
            max={0.8}
            step={0.05}
          />
        </>
      }
      readouts={[
        { label: 'Pearson Correlation ($r$)', value: fmt(results.pearson) },
        { label: 'Spearman Rank ($\\rho$)', value: fmt(results.spearman) },
        { label: 'Distance Correlation (dCor)', value: fmt(results.dcor) },
        { label: 'Mutual Information (MI)', value: `${fmt(results.mi)} nats` },
      ]}
    >
      <ResponsiveChart aspect={2} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
