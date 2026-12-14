import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'

type EdaModeOption = 'anscombe' | 'kde' | 'heteroscedastic'

const EDA_MODE_OPTIONS: { value: EdaModeOption; label: string }[] = [
  { value: 'anscombe', label: 'Anscombe’s Quartet (Identical Stats, Different Shapes)' },
  { value: 'kde', label: 'Univariate KDE (Under- vs Over-Smoothing Bandwidth)' },
  { value: 'heteroscedastic', label: 'Bivariate Geometry (Heteroscedasticity & Fan Shapes)' },
]

type AnscombeSetOption = 'I' | 'II' | 'III' | 'IV'

const ANSCOMBE_SET_OPTIONS: { value: AnscombeSetOption; label: string }[] = [
  { value: 'I', label: 'Dataset I (Linear with Noise)' },
  { value: 'II', label: 'Dataset II (Non-Linear Quadratic Curve)' },
  { value: 'III', label: 'Dataset III (Linear with Extreme Outlier)' },
  { value: 'IV', label: 'Dataset IV (Single High-Leverage Point)' },
]

export function ExploratoryDataAnalysisVisualizer() {
  const { values, set } = useParams({
    edaMode: 'anscombe' as EdaModeOption,
    anscombeSet: 'I' as AnscombeSetOption,
    kdeSmoothing: 1.0,
    heteroSpread: 2.0,
  })

  const { edaMode, anscombeSet, kdeSmoothing, heteroSpread } = values

  const results = useMemo(() => {
    if (edaMode === 'anscombe') {
      // Francis Anscombe's 4 famous 11-point datasets
      // All have mean(x) = 9.0, mean(y) = 7.50, var(x) = 11.0, var(y) = 4.12, corr = 0.816
      let xVals: number[] = []
      let yVals: number[] = []

      if (anscombeSet === 'I') {
        xVals = [10, 8, 13, 9, 11, 14, 6, 4, 12, 7, 5]
        yVals = [8.04, 6.95, 7.58, 8.81, 8.33, 9.96, 7.24, 4.26, 10.84, 4.82, 5.68]
      } else if (anscombeSet === 'II') {
        xVals = [10, 8, 13, 9, 11, 14, 6, 4, 12, 7, 5]
        yVals = [9.14, 8.14, 8.74, 8.77, 9.26, 8.1, 6.13, 3.1, 9.13, 7.26, 4.74]
      } else if (anscombeSet === 'III') {
        xVals = [10, 8, 13, 9, 11, 14, 6, 4, 12, 7, 5]
        yVals = [7.46, 6.77, 12.74, 7.11, 7.81, 8.84, 6.08, 5.39, 8.15, 6.42, 5.73]
      } else {
        // IV
        xVals = [8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 19]
        yVals = [6.58, 5.76, 7.71, 8.84, 8.47, 7.04, 5.25, 5.56, 7.91, 6.89, 12.5]
      }

      // Regression line: y = 3.0 + 0.5 * x
      const xLine = [3, 20]
      const yLine = [3.0 + 0.5 * 3, 3.0 + 0.5 * 20]

      return {
        x: xVals,
        y: yVals,
        lineX: xLine,
        lineY: yLine,
        statSummary: 'Mean x=9.0, Mean y=7.50, Corr=0.816, Slope=0.50',
      }
    } else if (edaMode === 'kde') {
      // Bimodal density with 2 Gaussian components at mu=3 and mu=7
      const xGrid = Array.from({ length: 40 }, (_, i) => 0.5 + i * 0.25)
      const h = 0.8 * kdeSmoothing

      const densities = xGrid.map((x) => {
        // true underlying mixture
        const g1 = (0.5 / (h * Math.sqrt(2 * Math.PI))) * Math.exp(-Math.pow(x - 3.2, 2) / (2 * h * h))
        const g2 = (0.5 / (h * Math.sqrt(2 * Math.PI))) * Math.exp(-Math.pow(x - 7.2, 2) / (2 * h * h))
        return (g1 + g2) * 25
      })

      return {
        x: xGrid,
        y: densities,
        lineX: xGrid,
        lineY: densities,
        statSummary:
          kdeSmoothing < 0.6
            ? 'Undersmoothed (Spurious Variance Noise)'
            : kdeSmoothing > 1.6
              ? 'Oversmoothed (Bimodal Modes Blurred)'
              : 'Optimal Bandwidth (Recovers Both Modes)',
      }
    } else {
      // Heteroscedastic fan: 15 points
      const xVals = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
      const yVals = xVals.map((x, i) => {
        const spread = (x / 16) * heteroSpread * 3.0
        const sign = i % 2 === 0 ? 1 : -1
        return 3.0 + 0.5 * x + sign * spread
      })

      const xLine = [2, 16]
      const yLine = [3.0 + 0.5 * 2, 3.0 + 0.5 * 16]

      return {
        x: xVals,
        y: yVals,
        lineX: xLine,
        lineY: yLine,
        statSummary: `Heteroscedasticity: Variance scales with X (Spread factor: ${heteroSpread.toFixed(1)})`,
      }
    }
  }, [edaMode, anscombeSet, kdeSmoothing, heteroSpread])

  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          ...(edaMode !== 'kde'
            ? [
                lines([
                  {
                    name: 'Fitted OLS Regression Line',
                    x: results.lineX,
                    y: results.lineY,
                    colour: t.tab2,
                    width: 1.8,
                    dash: 'dashed',
                  },
                ]),
              ]
            : []),
          ...(edaMode === 'kde'
            ? [lines([{ name: 'Estimated Density Profile', x: results.x, y: results.y, colour: t.tab0, width: 2.5 }])]
            : [points([{ name: 'Observed Samples', x: results.x, y: results.y, colour: t.tab0, size: 8 }])]),
        ],
        {
          figure: fig,
          title: 'Exploratory Data Geometry',
          x: {
            label:
              edaMode === 'anscombe'
                ? 'Anscombe Feature X'
                : edaMode === 'kde'
                  ? 'Continuous Value Scale'
                  : 'Predictor X (Variance Expands with X)',
            limits: (edaMode === 'anscombe' ? [2, 20] : edaMode === 'kde' ? [0, 10.5] : [1, 17]) as [number, number],
          },
          y: {
            label: edaMode === 'kde' ? 'Estimated Kernel Density (%)' : 'Outcome / Feature Y',
            limits: (edaMode === 'kde' ? [0, 45] : [2, 14]) as [number, number],
          },
        },
      ),
    [edaMode, results, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Exploratory Data Analysis: Geometry Beyond Summary Statistics"
      caption="Exploratory plots show shapes that summary statistics conceal, in three views chosen in the menu: Anscombe's quartet, the sensitivity of a kernel density estimate to its bandwidth, and heteroscedastic fan shapes."
      controls={
        <>
          <Select
            label="exploratory diagnostic lens"
            value={edaMode}
            options={EDA_MODE_OPTIONS}
            onChange={(v) => set({ edaMode: v })}
          />
          <Select
            label="Anscombe quartet dataset"
            value={anscombeSet}
            options={ANSCOMBE_SET_OPTIONS}
            onChange={(v) => set({ anscombeSet: v })}
          />
          <NumberField
            label="KDE bandwidth factor ($h / h_{\text{Silverman}}$)"
            value={kdeSmoothing}
            onChange={(v) => set({ kdeSmoothing: v })}
            min={0.3}
            max={2.5}
            step={0.1}
          />
          <NumberField
            label="heteroscedastic variance fan severity"
            value={heteroSpread}
            onChange={(v) => set({ heteroSpread: v })}
            min={0.5}
            max={3.5}
            step={0.5}
          />
        </>
      }
      readouts={[
        ...(edaMode === 'anscombe'
          ? [
              { label: 'Linear Fit Metrics', value: results.statSummary },
              {
                label: 'Visual Diagnostic',
                value:
                  anscombeSet === 'I'
                    ? 'Legitimate noisy linear relationship'
                    : anscombeSet === 'II'
                      ? 'Severe non-linearity (requires polynomial/spline)'
                      : anscombeSet === 'III'
                        ? 'Single outlier severely distorts slope'
                        : 'Single high-leverage point creates artificial correlation',
              },
            ]
          : []),
        ...(edaMode === 'kde'
          ? [
              { label: 'Smoothing Status', value: results.statSummary },
              { label: 'Bandwidth Setting', value: `h = ${(0.8 * kdeSmoothing).toFixed(2)}` },
            ]
          : []),
        ...(edaMode === 'heteroscedastic'
          ? [
              { label: 'Residual Diagnostic', value: 'Non-constant variance across X domain' },
              { label: 'Modeling Impact', value: 'OLS standard errors biased; requires WLS or quantile loss' },
            ]
          : []),
      ]}
    >
      <ResponsiveChart aspect={2} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
