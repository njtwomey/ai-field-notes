import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'

type Strategy = 'native' | 'frozen_imputer' | 'fallback_cascade'

const STRATEGY_OPTIONS: { value: Strategy; label: string }[] = [
  { value: 'native', label: 'tree native split routing (XGBoost)' },
  { value: 'frozen_imputer', label: 'frozen training imputer + indicator' },
  { value: 'fallback_cascade', label: 'dedicated fallback model cascade' },
]

export function PredictionTimeMissingnessExplorer() {
  const { values, set } = useParams({ strategy: 'native' as Strategy, productionMissingRate: 0.15, inputX: 1.2 })

  const results = useMemo(() => {
    // True underlying target: Y = 1.5 * X1 + 2.0 * X2
    // Suppose X2 is the vulnerable feature that goes missing in production
    // Training baseline: X1 ~ N(0, 1), X2 ~ N(0, 1), trained with 5% missingness
    const x1 = values.inputX
    const trueX2 = 0.8
    const trueY = 1.5 * x1 + 2.0 * trueX2 // ~ 1.5 * x1 + 1.6

    // Under production missingness, X2 is unavailable
    // Evaluate predictions under the three strategies:
    let predY = 0
    let errorStd = 0
    let latencyMs = 0
    let riskLevel = 'Low'

    if (values.strategy === 'native') {
      // Tree native routing: if trained with minimal missingness, default branch is assigned
      // If default direction was "left" (mean X2 ~ 0), it predicts based on default leaf
      // When X2 goes missing, prediction reverts to default split
      predY = 1.5 * x1 + 2.0 * 0.1 // default branch roughly assumes near-zero X2
      // If production missing rate is much higher than training (5%), risk increases
      errorStd = Math.abs(trueY - predY) * (0.8 + values.productionMissingRate)
      latencyMs = 0.4
      riskLevel = values.productionMissingRate > 0.25 ? 'High (silent drift)' : 'Moderate'
    } else if (values.strategy === 'frozen_imputer') {
      // Frozen training median: X2 replaced by frozen train median (0.0) + indicator M=1
      // Model linear adjustment with beta_M:
      predY = 1.5 * x1 + 0.0 + 0.3 // beta_M offset
      errorStd = Math.abs(trueY - predY) * 0.7
      latencyMs = 2.1
      riskLevel = 'Low (stateless & stable)'
    } else {
      // Dedicated fallback model: trained explicitly without X2!
      // Optimally marginalized: E[Y | X1] = 1.5 * X1 + 2.0 * E[X2 | X1] = 1.5 * X1
      predY = 1.5 * x1 + 0.0
      errorStd = 0.6 // calibrated residual variance of marginalized model
      latencyMs = 0.6
      riskLevel = 'Minimal (calibrated variance)'
    }

    // Prediction curve across X1 in [-2, 2]
    const xGrid: number[] = []
    const trueCurve: number[] = []
    const predCurve: number[] = []
    const upperCiCurve: number[] = []
    const lowerCiCurve: number[] = []

    for (let x = -2.0; x <= 2.05; x += 0.2) {
      xGrid.push(x)
      const ty = 1.5 * x + 2.0 * trueX2
      let py = 0
      if (values.strategy === 'native') py = 1.5 * x + 0.2
      else if (values.strategy === 'frozen_imputer') py = 1.5 * x + 0.3
      else py = 1.5 * x

      trueCurve.push(ty)
      predCurve.push(py)
      upperCiCurve.push(py + 1.96 * errorStd)
      lowerCiCurve.push(py - 1.96 * errorStd)
    }

    const queryPointX = [x1]
    const queryPointY = [predY]

    return {
      trueY,
      predY,
      errorAbs: Math.abs(trueY - predY),
      errorStd,
      latencyMs,
      riskLevel,
      xGrid,
      trueCurve,
      predCurve,
      upperCiCurve,
      lowerCiCurve,
      queryPointX,
      queryPointY,
    }
  }, [values.strategy, values.productionMissingRate, values.inputX])

  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'ground truth response (when X₂ is observed)',
              x: results.xGrid,
              y: results.trueCurve,
              colour: t.tab2,
              dash: 'dashed',
              width: 1.5,
            },
            { name: 'serving model prediction ŷ', x: results.xGrid, y: results.predCurve, colour: t.tab0, width: 2.5 },
            {
              name: 'uncertainty upper bound',
              x: results.xGrid,
              y: results.upperCiCurve,
              colour: t.tab1,
              width: 1,
              opacity: 0.45,
            },
            {
              name: 'uncertainty lower bound',
              x: results.xGrid,
              y: results.lowerCiCurve,
              colour: t.tab1,
              width: 1,
              opacity: 0.45,
            },
          ]),
          points([
            {
              name: 'current query prediction',
              x: results.queryPointX,
              y: results.queryPointY,
              colour: t.tab0,
              size: 7,
            },
          ]),
        ],
        {
          figure: fig,
          title: 'Serving prediction response across feature values',
          x: { label: 'observed query feature X₁', limits: [-2.0, 2.0] },
          y: { label: 'model prediction ŷ vs ground truth y', limits: [-3.0, 5.0] },
        },
      ),
    [results, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Prediction-time missingness strategies and fallback calibration"
      caption="When vulnerable feature X₂ is missing at prediction time, different production strategies respond differently. Native tree routing routes queries down pre-compiled default branches with zero latency overhead, but risks silent divergence if production missingness exceeds training rates. Frozen training imputers ensure stateless repeatability. Dedicated fallback cascades invoke a model trained without X₂, guaranteeing calibrated marginal uncertainty."
      controls={
        <>
          <Select
            label="serving strategy"
            value={values.strategy}
            options={STRATEGY_OPTIONS}
            onChange={(v) => set({ strategy: v })}
          />
          <NumberField
            label="production missingness rate"
            value={values.productionMissingRate}
            onChange={(v) => set({ productionMissingRate: v })}
            min={0.0}
            max={0.5}
            step={0.05}
          />
          <NumberField
            label="query feature X₁ value"
            value={values.inputX}
            onChange={(v) => set({ inputX: v })}
            min={-2.0}
            max={2.0}
            step={0.2}
          />
        </>
      }
      readouts={[
        { label: 'serving prediction ŷ', value: results.predY.toFixed(2) },
        { label: 'ground truth y', value: results.trueY.toFixed(2) },
        { label: 'absolute error |y - ŷ|', value: results.errorAbs.toFixed(2) },
        { label: 'serving latency', value: `${results.latencyMs.toFixed(1)} ms` },
        { label: 'operational risk', value: results.riskLevel },
      ]}
    >
      <ResponsiveChart aspect={2} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
