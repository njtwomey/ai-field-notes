import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'
import { knnImputer } from 'omai-engine/learn/preprocessing'
import { linearModel } from 'omai-engine/linear'
import { corrcoef, mean, variance } from 'omai-engine/stats'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item, toArray } from 'omai-engine/tensor'

const SAMPLE_SIZE = 140

type Method = 'mean' | 'deterministic' | 'stochastic' | 'knn'

const METHOD_OPTIONS: { value: Method; label: string }[] = [
  { value: 'mean', label: 'unconditional mean' },
  { value: 'deterministic', label: 'deterministic regression' },
  { value: 'stochastic', label: 'stochastic regression' },
  { value: 'knn', label: 'k-nearest neighbour ($k = 3$)' },
]

export function SingleImputationVisualizer() {
  const { values, set } = useParams({ method: 'mean' as Method, missingRate: 0.35, seed: 5 })

  const results = useMemo(() => {
    const rng = new Generator(keyFromPath(0, values.seed))
    const rawX: number[] = []
    const rawY: number[] = []

    // Generate correlated bivariate Gaussian: X ~ N(0, 1), Y = 0.8 * X + eps, eps ~ N(0, 0.6^2)
    for (let i = 0; i < SAMPLE_SIZE; i++) {
      const x = item(rng.normal([], 0, 1))
      const eps = item(rng.normal([], 0, 0.6))
      const y = 0.8 * x + eps
      rawX.push(x)
      rawY.push(y)
    }

    // Determine missingness in Y (MCAR coin flips)
    const isObserved: boolean[] = []
    for (let i = 0; i < SAMPLE_SIZE; i++) {
      isObserved.push(item(rng.uniform([])) >= values.missingRate)
    }

    const obsIndices: number[] = []
    const misIndices: number[] = []
    for (let i = 0; i < SAMPLE_SIZE; i++) {
      if (isObserved[i]) obsIndices.push(i)
      else misIndices.push(i)
    }

    // Calculate stats on observed subset
    const nObs = obsIndices.length
    const obsXs = obsIndices.map((idx) => rawX[idx])
    const obsYs = obsIndices.map((idx) => rawY[idx])
    const meanObsY = nObs > 0 ? mean(obsYs) : 0

    // Least-squares fit of Y on X over the observed rows, and its residual spread
    const ols = nObs >= 3 ? linearModel({ alpha: 0 }).fit({ x: obsXs.map((x) => [x]), y: obsYs }).params : undefined
    const beta1 = ols?.coef[0] ?? 0.8
    const beta0 = ols?.intercept ?? meanObsY
    const residuals = obsIndices.map((idx) => rawY[idx] - (beta0 + beta1 * rawX[idx]))
    const residualVar = Math.max(0.01, nObs >= 3 ? variance(residuals, { ddof: 2 }) : 0)
    const residualStd = Math.sqrt(residualVar)

    // k-NN (k = 3) fills: each missing Y is the mean Y of the three observed rows nearest in X
    const rows = rawX.map((x, i) => [x, isObserved[i] ? rawY[i] : Number.NaN])
    const knnFilled =
      values.method === 'knn' && nObs >= 3
        ? (toArray(knnImputer({ nNeighbors: 3 }).fit({ x: rows }).transform(rows)) as number[][])
        : undefined

    // Compute imputed values
    const imputedY = [...rawY]

    for (const idx of misIndices) {
      const x = rawX[idx]
      if (values.method === 'mean') {
        imputedY[idx] = meanObsY
      } else if (values.method === 'deterministic') {
        imputedY[idx] = beta0 + beta1 * x
      } else if (values.method === 'stochastic') {
        imputedY[idx] = beta0 + beta1 * x + item(rng.normal([], 0, residualStd))
      } else {
        imputedY[idx] = knnFilled?.[idx]?.[1] ?? meanObsY
      }
    }

    // Full imputed dataset statistics, and the same on the true (complete) data
    const varImpY = variance(imputedY, { ddof: 1 })
    const trueVarY = variance(rawY, { ddof: 1 })
    const corrImp = (toArray(corrcoef(rawX, imputedY)) as number[][])[0][1]
    const trueCorr = (toArray(corrcoef(rawX, rawY)) as number[][])[0][1]

    const obsX = obsIndices.map((i) => rawX[i])
    const obsY = obsIndices.map((i) => rawY[i])
    const misX = misIndices.map((i) => rawX[i])
    const impYValues = misIndices.map((i) => imputedY[i])

    // Regression lines for comparison
    const curveX = [-3, -2, -1, 0, 1, 2, 3]
    const regressionLine = curveX.map((x) => beta0 + beta1 * x)
    const meanLine = curveX.map(() => meanObsY)

    return {
      obsX,
      obsY,
      misX,
      impYValues,
      varImpY,
      trueVarY,
      corrImp,
      trueCorr,
      nObs,
      nMis: misIndices.length,
      curveX,
      regressionLine,
      meanLine,
    }
  }, [values.method, values.missingRate, values.seed])

  const varRatio = results.trueVarY > 0 ? (results.varImpY / results.trueVarY) * 100 : 100

  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([
            { name: 'observed data points', x: results.obsX, y: results.obsY, colour: t.tab0, size: 5 },
            { name: 'imputed values (synthetic)', x: results.misX, y: results.impYValues, colour: t.tab1, size: 5 },
          ]),
          ...(values.method === 'mean'
            ? [
                lines([
                  {
                    name: 'unconditional mean level',
                    x: results.curveX,
                    y: results.meanLine,
                    colour: t.tab1,
                    dash: 'dashed',
                    width: 2,
                  },
                ]),
              ]
            : []),
          ...(values.method === 'deterministic' || values.method === 'stochastic'
            ? [
                lines([
                  {
                    name: 'fitted regression line',
                    x: results.curveX,
                    y: results.regressionLine,
                    colour: t.tab2,
                    dash: 'dashed',
                    width: 2,
                  },
                ]),
              ]
            : []),
        ],
        {
          figure: fig,
          title: 'Single imputation points and reference geometry',
          x: { label: 'feature $X$ (observed)', limits: [-3, 3] },
          y: { label: 'target $Y$ (observed or imputed)', limits: [-3, 3] },
        },
      ),
    [results, values.method, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Variance collapse and correlation distortion under single imputation"
      caption="140 draws of $Y = 0.8 X + \varepsilon$ with noise $\varepsilon$ of standard deviation 0.6, with the chosen fraction of $Y$ missing and filled by single imputation. Observed points are blue and imputed values orange. Mean imputation puts every filled value on the observed mean (orange, dashed), which shrinks the variance of $Y$ and weakens its correlation with $X$. Deterministic regression puts them on the fitted line (green, dashed) with no residual scatter, which strengthens the correlation. Stochastic regression adds Gaussian noise with the residual variance and restores the scatter. Nearest-neighbour imputation fills each value with the mean $Y$ of the 3 observed rows nearest in $X$. Whatever the method, analysing the filled dataset as if it were complete understates standard errors, because it ignores the uncertainty of the filled values."
      controls={
        <>
          <Select
            label="imputation method"
            value={values.method}
            options={METHOD_OPTIONS}
            onChange={(v) => set({ method: v })}
          />
          <NumberField
            label="missingness fraction"
            value={values.missingRate}
            onChange={(v) => set({ missingRate: v })}
            min={0.1}
            max={0.6}
            step={0.05}
          />
          <NumberField
            label="sample seed"
            value={values.seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={20}
            integer
          />
        </>
      }
      readouts={[
        {
          label: 'imputed variance $\\mathrm{Var}(Y)$',
          value: `${results.varImpY.toFixed(2)} (${varRatio.toFixed(0)}% of true)`,
        },
        {
          label: 'correlation $\\mathrm{Corr}(X, Y)$',
          value: `${results.corrImp.toFixed(2)} (true: ${results.trueCorr.toFixed(2)})`,
        },
        { label: 'complete cases', value: `${results.nObs} / ${SAMPLE_SIZE}` },
        { label: 'imputed values', value: `${results.nMis}` },
      ]}
    >
      <ResponsiveChart aspect={2} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
