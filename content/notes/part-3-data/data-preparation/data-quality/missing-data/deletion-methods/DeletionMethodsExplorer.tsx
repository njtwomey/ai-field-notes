import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'

export function DeletionMethodsExplorer() {
  const { values, set } = useParams({ missingRate: 0.05, numFeatures: 20, totalRows: 1000 })

  const p = values.missingRate
  const D = values.numFeatures
  const N = values.totalRows

  // Analytical retention: P(complete) = (1 - p)^D under independent missingness
  const retentionFraction = Math.pow(1 - p, D)
  const retainedRows = Math.round(N * retentionFraction)
  const lostFraction = 1 - retentionFraction

  // Pairwise retention: P(both j and k observed) = (1 - p)^2
  const pairwiseFraction = Math.pow(1 - p, 2)
  const pairwiseRows = Math.round(N * pairwiseFraction)

  // Generate retention curves for D = 1 to 60 for different missingness rates: 2%, 5%, 10%, and current p
  const dRange = useMemo(() => Array.from({ length: 60 }, (_, i) => i + 1), [])

  const currentCurveY = useMemo(() => {
    return dRange.map((d) => Math.pow(1 - p, d) * 100)
  }, [dRange, p])

  const benchmarkCurve2 = useMemo(() => {
    return dRange.map((d) => Math.pow(1 - 0.02, d) * 100)
  }, [dRange])

  const benchmarkCurve10 = useMemo(() => {
    return dRange.map((d) => Math.pow(1 - 0.1, d) * 100)
  }, [dRange])

  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'benchmark $p$ = 2% per column',
              x: dRange,
              y: benchmarkCurve2,
              colour: t.tab1,
              dash: 'dashed',
              width: 1.5,
            },
            {
              name: `current rate $p$ = ${(p * 100).toFixed(0)}% per column`,
              x: dRange,
              y: currentCurveY,
              colour: t.tab0,
              width: 2.5,
            },
            {
              name: 'benchmark $p$ = 10% per column',
              x: dRange,
              y: benchmarkCurve10,
              colour: t.tab2,
              dash: 'dashed',
              width: 1.5,
            },
          ]),
          points([{ name: 'current configuration', x: [D], y: [retentionFraction * 100], colour: t.tab0, size: 7 }]),
        ],
        {
          figure: fig,
          title: 'Complete-case retention vs feature dimensionality',
          x: { label: 'feature dimension $D$', limits: [1, 60] },
          y: { label: 'complete rows retained (%)', limits: [0, 100] },
        },
      ),
    [dRange, benchmarkCurve2, currentCurveY, benchmarkCurve10, p, D, retentionFraction, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Exponential row loss in complete-case analysis"
      caption="Under independent missingness across features with per-column rate $p$, the probability of retaining a complete row decays exponentially as $(1 - p)^D$. Even with a modest 5% missingness rate, scaling to $D = 40$ features discards over 87% of observations. Pairwise deletion preserves $(1 - p)^2 \approx$ 90% of records for each bivariate cell, but risks producing non-positive semi-definite covariance matrices."
      controls={
        <>
          <NumberField
            label="missing per feature $p$"
            value={values.missingRate}
            onChange={(v) => set({ missingRate: v })}
            min={0.01}
            max={0.2}
            step={0.01}
          />
          <NumberField
            label="feature count $D$"
            value={values.numFeatures}
            onChange={(v) => set({ numFeatures: v })}
            min={2}
            max={60}
            integer
          />
          <NumberField
            label="sample size $N$"
            value={values.totalRows}
            onChange={(v) => set({ totalRows: v })}
            min={100}
            max={5000}
            integer
          />
        </>
      }
      readouts={[
        { label: 'complete cases $N_{cc}$', value: `${retainedRows} (${(retentionFraction * 100).toFixed(1)}%)` },
        { label: 'discarded rows', value: `${N - retainedRows} (${(lostFraction * 100).toFixed(1)}%)` },
        { label: 'pairwise cell $N_{jk}$', value: `${pairwiseRows} (${(pairwiseFraction * 100).toFixed(1)}%)` },
        {
          label: 'relative efficiency $N_{cc} / N_{jk}$',
          value: `${(retentionFraction / pairwiseFraction).toFixed(3)}`,
        },
      ]}
    >
      <ResponsiveChart aspect={2} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
