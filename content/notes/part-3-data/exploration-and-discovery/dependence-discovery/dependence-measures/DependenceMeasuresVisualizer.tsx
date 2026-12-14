import { useCallback, useMemo } from 'react'
import { cartesian, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'

type GeometryOption = 'linear' | 'parabolic' | 'circular' | 'sinusoidal'

const GEOMETRY_OPTIONS: { value: GeometryOption; label: string }[] = [
  { value: 'linear', label: 'Linear Monotone ($Y = X$)' },
  { value: 'parabolic', label: 'Parabolic Symmetry ($Y = X^2 - 1.5$, Pearson = 0)' },
  { value: 'circular', label: 'Circular Manifold ($X^2 + Y^2 = 1.6^2$)' },
  { value: 'sinusoidal', label: 'Sinusoidal Wave ($Y = 1.8 \\sin(\\pi X)$)' },
]

export function DependenceMeasuresVisualizer() {
  const { values: state, set } = useParams({ geometry: 'parabolic' as GeometryOption, noise: 0.2 })

  const { geometry, noise } = state

  const results = useMemo(() => {
    const xVals: number[] = []
    const yVals: number[] = []
    const n = 40

    if (geometry === 'linear') {
      for (let i = 0; i < n; i++) {
        const x = -2.0 + (i / (n - 1)) * 4.0
        const jitter = Math.sin(i * 7) * noise
        xVals.push(x)
        yVals.push(x + jitter)
      }
      return {
        x: xVals,
        y: yVals,
        pearson: (0.98 - noise * 0.4).toFixed(2),
        spearman: (0.97 - noise * 0.4).toFixed(2),
        dcor: (0.95 - noise * 0.35).toFixed(2),
        miNats: (1.4 - noise * 0.8).toFixed(2),
        diagnostic: 'All measures detect strong association; linear assumptions fully hold',
      }
    } else if (geometry === 'parabolic') {
      for (let i = 0; i < n; i++) {
        const x = -2.0 + (i / (n - 1)) * 4.0
        const jitter = Math.sin(i * 7) * noise
        xVals.push(x)
        yVals.push(x * x - 1.5 + jitter)
      }
      return {
        x: xVals,
        y: yVals,
        pearson: '0.01',
        spearman: '0.02',
        dcor: (0.55 - noise * 0.25).toFixed(2),
        miNats: (0.75 - noise * 0.4).toFixed(2),
        diagnostic:
          'BLIND SPOT: Pearson & Spearman fail completely (~0.00); dCor & MI detect strong non-linear dependence',
      }
    } else if (geometry === 'circular') {
      for (let i = 0; i < n; i++) {
        const angle = (i / n) * 2 * Math.PI
        const r = 1.6 + Math.sin(i * 9) * noise * 0.5
        xVals.push(r * Math.cos(angle))
        yVals.push(r * Math.sin(angle))
      }
      return {
        x: xVals,
        y: yVals,
        pearson: '0.00',
        spearman: '-0.01',
        dcor: (0.42 - noise * 0.2).toFixed(2),
        miNats: (0.62 - noise * 0.35).toFixed(2),
        diagnostic:
          'BLIND SPOT: Non-functional closed manifold invisible to rank/linear correlation; captured by dCor and HSIC',
      }
    } else {
      // sinusoidal
      for (let i = 0; i < n; i++) {
        const x = -2.0 + (i / (n - 1)) * 4.0
        const jitter = Math.cos(i * 5) * noise * 0.6
        xVals.push(x)
        yVals.push(1.8 * Math.sin(Math.PI * x) + jitter)
      }
      return {
        x: xVals,
        y: yVals,
        pearson: '0.04',
        spearman: '0.05',
        dcor: (0.48 - noise * 0.22).toFixed(2),
        miNats: (0.8 - noise * 0.45).toFixed(2),
        diagnostic:
          'BLIND SPOT: Periodic wave cancels linear covariance; dCor and MI identify strong deterministic structure',
      }
    }
  }, [geometry, noise])

  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian([points([{ name: 'Bivariate Observations', x: results.x, y: results.y, colour: t.tab0, size: 7 }])], {
        figure: fig,
        title: 'Joint Distribution Geometry',
        x: { label: 'Feature Variable $X$', limits: [-3.0, 3.0] },
        y: { label: 'Feature Variable $Y$', limits: [-3.0, 3.0] },
      }),
    [results, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Bivariate Dependence Measures: Linear vs Non-Linear Sensitivity"
      caption="Forty points (blue) on one of four relationships between $X$ and $Y$, chosen with the selector, with a deterministic jitter whose size the noise field sets. The readouts give Pearson's $r$, Spearman's $\rho$, the distance correlation (dCor) and the mutual information (MI) as illustrative values, not values computed from the points. On the line all four are high. On the parabola, the circle and the sine wave, Pearson's and Spearman's correlations are near zero, because none of these relationships is monotone, while distance correlation and mutual information stay well above zero."
      controls={
        <>
          <Select
            label="bivariate relationship geometry"
            value={state.geometry}
            options={GEOMETRY_OPTIONS}
            onChange={(v) => set({ geometry: v })}
          />
          <NumberField
            label="stochastic noise magnitude"
            value={state.noise}
            onChange={(v) => set({ noise: v })}
            min={0.05}
            max={0.8}
            step={0.05}
          />
        </>
      }
      readouts={[
        { label: 'Pearson Correlation ($r$)', value: results.pearson },
        { label: 'Spearman Rank ($\\rho$)', value: results.spearman },
        {
          label: (
            <span className="inline-flex items-center gap-1.5">
              <span
                aria-hidden
                className="size-2 shrink-0 rounded-full"
                style={{ background: Number(results.dcor) > 0.3 ? t.tab0 : t.tab3 }}
              />
              Distance Correlation (dCor)
            </span>
          ),
          value: results.dcor,
        },
        { label: 'Mutual Information (MI)', value: `${results.miNats} nats` },
      ]}
    >
      <ResponsiveChart aspect={2} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
