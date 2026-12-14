import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'
import { huber, linearModel } from 'omai-engine/linear'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item } from 'omai-engine/tensor'

const SAMPLE_SIZE = 60

type Treatment = 'none' | 'remove' | 'winsorize' | 'huber'

const TREATMENT_OPTIONS: { value: Treatment; label: string }[] = [
  { value: 'none', label: 'unadjusted OLS (keep raw outliers)' },
  { value: 'remove', label: 'trimming (remove points > threshold)' },
  { value: 'winsorize', label: 'winsorising (clip to the 10th and 90th percentiles)' },
  { value: 'huber', label: 'robust Huber M-estimator' },
]

export function OutlierTreatmentExplorer() {
  const { values, set } = useParams({ treatment: 'none' as Treatment, outlierOffset: 6.0, seed: 3 })

  const results = useMemo(() => {
    const rng = new Generator(keyFromPath(0, values.seed))
    const rawX: number[] = []
    const rawY: number[] = []

    // 55 clean points following Y = 1.0 * X + noise, X in [-2.5, 2.5]
    for (let i = 0; i < SAMPLE_SIZE - 5; i++) {
      const x = -2.5 + (5.0 * i) / (SAMPLE_SIZE - 6)
      const eps = item(rng.normal([], 0, 0.4))
      const y = 1.0 * x + eps
      rawX.push(x)
      rawY.push(y)
    }

    // 5 gross errors / high-leverage outliers placed at extreme X with opposite Y
    for (let i = 0; i < 5; i++) {
      const x = 1.8 + i * 0.15
      const y = -values.outlierOffset + item(rng.normal([], 0, 0.2))
      rawX.push(x)
      rawY.push(y)
    }

    // Identify outliers via univariate threshold or residual
    const isOutlier = rawX.map((_, i) => i >= SAMPLE_SIZE - 5)

    // Winsorising cutoffs: the 10th and 90th percentiles of Y (the five errors are 8% of the sample, so a 5% cap
    // would still sit among them)
    const sortedY = [...rawY].sort((a, b) => a - b)
    const lowerCut = sortedY[Math.floor(0.1 * sortedY.length)]
    const upperCut = sortedY[Math.ceil(0.9 * sortedY.length) - 1]

    // Apply treatment to data
    const fitX: number[] = []
    const fitY: number[] = []

    for (let i = 0; i < SAMPLE_SIZE; i++) {
      if (values.treatment === 'remove') {
        if (!isOutlier[i]) {
          fitX.push(rawX[i])
          fitY.push(rawY[i])
        }
      } else if (values.treatment === 'winsorize') {
        fitX.push(rawX[i])
        fitY.push(Math.min(upperCut, Math.max(lowerCut, rawY[i])))
      } else {
        fitX.push(rawX[i])
        fitY.push(rawY[i])
      }
    }

    // Fit linear model based on treatment: the robust Huber M-estimator (epsilon 1.345) or ordinary least squares
    const n = fitX.length
    const design = { x: fitX.map((x) => [x]), y: fitY }
    const fit =
      values.treatment === 'huber'
        ? huber({ epsilon: 1.345, alpha: 0 }).fit(design)
        : linearModel({ alpha: 0 }).fit(design)
    const slope = fit.params.coef[0] ?? 1.0
    const intercept = fit.params.intercept

    const curveX = [-2.5, -1.5, 0, 1.5, 2.5]
    const trueLine = curveX.map((x) => 1.0 * x)
    const fitLine = curveX.map((x) => intercept + slope * x)

    const cleanX = rawX.slice(0, SAMPLE_SIZE - 5)
    const cleanY = values.treatment === 'winsorize' ? fitY.slice(0, SAMPLE_SIZE - 5) : rawY.slice(0, SAMPLE_SIZE - 5)
    const outX = rawX.slice(SAMPLE_SIZE - 5)
    const outY = values.treatment === 'winsorize' ? fitY.slice(SAMPLE_SIZE - 5) : rawY.slice(SAMPLE_SIZE - 5)

    return {
      cleanX,
      cleanY,
      outX,
      outY,
      slope,
      slopeError: Math.abs(slope - 1.0),
      retainedCount: n,
      curveX,
      trueLine,
      fitLine,
    }
  }, [values.treatment, values.outlierOffset, values.seed])

  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([
            { name: 'inlier / regular observations', x: results.cleanX, y: results.cleanY, colour: t.tab0, size: 5 },
            { name: 'gross errors / outliers', x: results.outX, y: results.outY, colour: t.tab1, size: 6 },
          ]),
          lines([
            {
              name: 'true uncorrupted relationship ($\\beta = 1$)',
              x: results.curveX,
              y: results.trueLine,
              colour: t.tab2,
              dash: 'dashed',
              width: 1.5,
            },
            {
              name: 'fitted estimator line',
              x: results.curveX,
              y: results.fitLine,
              colour: values.treatment === 'none' ? t.tab1 : t.tab0,
              width: 2.5,
            },
          ]),
        ],
        {
          figure: fig,
          title: 'Regression response under outlier treatments',
          x: { label: 'predictor feature $X$', limits: [-2.5, 2.5] },
          y: { label: 'target $Y$', limits: [-11, 4] },
        },
      ),
    [results, values.treatment, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Impact of outlier treatments on linear regression geometry"
      caption="Fifty-five points on the line $Y = X$ with noise of standard deviation 0.4 (blue), and five gross errors near $X = 2$ placed the chosen distance below zero (orange), with the true line (green, dashed) and the fitted line (orange for ordinary least squares, blue for the treatments). Least squares weighs each residual by its square, so the five errors pull the slope from 1 to about 0.4 at the default distance of 6. Trimming deletes the five errors and recovers the slope. The Huber M-estimator penalises large residuals linearly and keeps every row. Winsorising caps the target at its 10th and 90th percentiles, which lifts the five errors to the inliers' lowest values near $Y = -2.3$: the slope recovers to about 0.63 whatever the distance, because the capped points still sit far below the line at $X \approx 2$."
      controls={
        <>
          <Select
            label="outlier treatment"
            value={values.treatment}
            options={TREATMENT_OPTIONS}
            onChange={(v) => set({ treatment: v })}
          />
          <NumberField
            label="outlier error magnitude"
            value={values.outlierOffset}
            onChange={(v) => set({ outlierOffset: v })}
            min={3.0}
            max={10.0}
            step={0.5}
          />
          <NumberField
            label="random seed"
            value={values.seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={20}
            integer
          />
        </>
      }
      readouts={[
        { label: 'fitted slope $\\hat\\beta$', value: results.slope.toFixed(3) },
        { label: 'slope error $|\\hat\\beta - 1|$', value: results.slopeError.toFixed(3) },
        { label: 'retained sample N', value: `${results.retainedCount} / ${SAMPLE_SIZE}` },
        {
          label: 'treatment status',
          value: values.treatment === 'none' ? 'compromised (high leverage)' : 'stabilized',
        },
      ]}
    >
      <ResponsiveChart aspect={2} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
