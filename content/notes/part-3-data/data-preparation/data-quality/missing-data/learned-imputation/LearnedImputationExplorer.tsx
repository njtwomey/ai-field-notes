import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'
import { pca } from 'omai-engine/decomposition'
import { randomForestRegressor } from 'omai-engine/ensembles'
import { linearModel } from 'omai-engine/linear'
import { mean } from 'omai-engine/stats'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item, toFlat } from 'omai-engine/tensor'

const SAMPLE_SIZE = 120

type Imputer = 'mean' | 'linear' | 'lowrank' | 'forest'

const IMPUTER_OPTIONS: { value: Imputer; label: string }[] = [
  { value: 'mean', label: 'unconditional mean' },
  { value: 'linear', label: 'linear regression' },
  { value: 'lowrank', label: 'iterative rank-1 PCA' },
  { value: 'forest', label: 'random forest (MissForest)' },
]

export function LearnedImputationExplorer() {
  const { values, set } = useParams({ imputer: 'forest' as Imputer, noiseLevel: 0.2, seed: 4 })

  const results = useMemo(() => {
    const rng = new Generator(keyFromPath(0, values.seed))
    const rawX: number[] = []
    const rawY: number[] = []

    // Generate non-linear sinusoidal manifold: Y = sin(X) * 1.5 + noise, X in [-3, 3]
    for (let i = 0; i < SAMPLE_SIZE; i++) {
      const x = item(rng.uniform([])) * 6 - 3
      const eps = item(rng.normal([], 0, values.noiseLevel))
      const y = Math.sin(x) * 1.5 + eps
      rawX.push(x)
      rawY.push(y)
    }

    // Introduce missingness in Y (35% missing)
    const isObserved: boolean[] = []
    for (let i = 0; i < SAMPLE_SIZE; i++) {
      isObserved.push(item(rng.uniform([])) >= 0.35)
    }

    const obsIndices: number[] = []
    const misIndices: number[] = []
    for (let i = 0; i < SAMPLE_SIZE; i++) {
      if (isObserved[i]) obsIndices.push(i)
      else misIndices.push(i)
    }

    const nObs = obsIndices.length
    const obsXs = obsIndices.map((idx) => rawX[idx])
    const obsYs = obsIndices.map((idx) => rawY[idx])
    const meanObsY = nObs > 0 ? mean(obsYs) : 0

    // Linear regression on observed
    const ols = nObs >= 2 ? linearModel({ alpha: 0 }).fit({ x: obsXs.map((x) => [x]), y: obsYs }).params : undefined
    const beta1 = ols?.coef[0] ?? 0
    const beta0 = ols?.intercept ?? meanObsY

    // Iterative rank-1 PCA imputation: fill the gaps with the mean, fit one principal axis to the filled table, move
    // each filled value onto the axis at its X1, and repeat. The fixed point puts every imputation on the principal
    // axis of the completed data.
    let axis = { mx: 0, my: meanObsY, slope: 0 }
    if (values.imputer === 'lowrank' && nObs >= 2) {
      let filled = rawY.map((y, i) => (isObserved[i] ? y : meanObsY))
      for (let it = 0; it < 20; it++) {
        const p = pca.with({ nComponents: 1 }).fit({ x: rawX.map((x, i) => [x, filled[i]]) }).params
        const [vx, vy] = p.components[0]
        axis = { mx: p.mean[0], my: p.mean[1], slope: vy / vx }
        filled = filled.map((y, i) => (isObserved[i] ? y : axis.my + axis.slope * (rawX[i] - axis.mx)))
      }
    }

    // MissForest with one observed feature is a single random forest of X2 on X1 (no iteration is needed)
    const forest =
      values.imputer === 'forest' && nObs >= 2
        ? randomForestRegressor({ nEstimators: 30, minSamplesLeaf: 3 }).fit(
            { x: obsXs.map((x) => [x]), y: obsYs },
            { key: keyFromPath(values.seed, 1) },
          )
        : undefined

    // The imputer's conditional mean of Y at each x
    const predict = (xs: number[]): number[] => {
      if (values.imputer === 'mean') return xs.map(() => meanObsY)
      if (values.imputer === 'linear') return xs.map((x) => beta0 + beta1 * x)
      if (values.imputer === 'lowrank') return xs.map((x) => axis.my + axis.slope * (x - axis.mx))
      if (!forest) return xs.map(() => meanObsY)
      return Array.from(toFlat(forest.predict(xs.map((x) => [x]))))
    }

    // Impute missing values based on selected model
    const imputedY = [...rawY]
    const imputed = predict(misIndices.map((idx) => rawX[idx]))
    misIndices.forEach((idx, j) => {
      imputedY[idx] = imputed[j]
    })

    // Calculate NRMSE on missing entries
    let sse = 0
    let varTrue = 0
    const meanTrueMis = misIndices.reduce((sum, idx) => sum + rawY[idx], 0) / Math.max(1, misIndices.length)

    for (const idx of misIndices) {
      const err = imputedY[idx] - rawY[idx]
      sse += err * err
      const dev = rawY[idx] - meanTrueMis
      varTrue += dev * dev
    }

    const mse = sse / Math.max(1, misIndices.length)
    const rmse = Math.sqrt(mse)
    const nrmse = varTrue > 1e-6 ? rmse / Math.sqrt(varTrue / misIndices.length) : rmse

    // Prediction curve across domain [-3, 3]
    const curveX = Array.from({ length: 61 }, (_, i) => -3 + i * 0.1)
    const predCurveY = predict(curveX)

    const obsX = obsIndices.map((i) => rawX[i])
    const obsY = obsIndices.map((i) => rawY[i])
    const misX = misIndices.map((i) => rawX[i])
    const impYValues = misIndices.map((i) => imputedY[i])

    return {
      obsX,
      obsY,
      misX,
      impYValues,
      nrmse,
      rmse,
      nObs,
      nMis: misIndices.length,
      curveX,
      predCurveY,
    }
  }, [values.imputer, values.noiseLevel, values.seed])

  const complexityLabel =
    values.imputer === 'mean'
      ? 'O(N)'
      : values.imputer === 'linear'
        ? 'O(N D²)'
        : values.imputer === 'lowrank'
          ? 'O(N D r)'
          : 'O(T · D · B · N log N)'

  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([
            { name: 'observed complete points', x: results.obsX, y: results.obsY, colour: t.tab0, size: 5 },
            { name: 'learned imputations', x: results.misX, y: results.impYValues, colour: t.tab1, size: 5 },
          ]),
          lines([
            {
              name: 'imputer conditional curve',
              x: results.curveX,
              y: results.predCurveY,
              colour: values.imputer === 'forest' ? t.tab0 : t.tab2,
              width: 2.5,
            },
          ]),
        ],
        {
          figure: fig,
          title: 'Learned conditional expectation and imputed points',
          x: { label: 'observed feature $X_1$', limits: [-3, 3] },
          y: { label: 'imputed feature $X_2$', limits: [-2.5, 2.5] },
        },
      ),
    [results, values.imputer, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Non-linear manifold recovery across learned imputation architectures"
      caption="120 points on $X_2 = 1.5 \sin X_1$ plus Gaussian noise of standard deviation $\sigma$, with $X_2$ removed at random from about 35% of them. The observed points are blue; the imputer's curve of $X_2$ given $X_1$ (blue for the forest, green for the others) fills in the missing values (orange). The mean fills every gap with one value. Linear regression and iterative rank-1 PCA (refit the principal axis of the completed table and move the imputations onto it, 20 times) follow only the overall trend; PCA's axis is steeper than the regression line because it minimises perpendicular rather than vertical distances. The random forest (30 trees, at least 3 points per leaf), which is what MissForest reduces to with a single observed feature, follows the sine and gives the lowest normalised root mean square error (NRMSE) in the readouts."
      controls={
        <>
          <Select
            label="learned imputer"
            value={values.imputer}
            options={IMPUTER_OPTIONS}
            onChange={(v) => set({ imputer: v })}
          />
          <NumberField
            label="manifold noise $\sigma$"
            value={values.noiseLevel}
            onChange={(v) => set({ noiseLevel: v })}
            min={0.1}
            max={0.5}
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
        { label: 'reconstruction NRMSE', value: results.nrmse.toFixed(3) },
        { label: 'absolute RMSE', value: results.rmse.toFixed(3) },
        { label: 'training complexity', value: complexityLabel },
        { label: 'imputed cells', value: `${results.nMis} / ${SAMPLE_SIZE}` },
      ]}
    >
      <ResponsiveChart aspect={2} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
