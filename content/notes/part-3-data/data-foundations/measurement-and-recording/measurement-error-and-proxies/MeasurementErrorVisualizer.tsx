import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'

type ViewMode = 'regression_lines' | 'reliability_decay'

const VIEW_MODE_OPTIONS: { value: ViewMode; label: string }[] = [
  { value: 'regression_lines', label: 'Regression Dilution (True $\\beta = 1.0$ vs Attenuated $\\hat{\\beta}$)' },
  {
    value: 'reliability_decay',
    label: 'Reliability Ratio $\\lambda = \\mathrm{Var}(X^*) / (\\mathrm{Var}(X^*) + \\mathrm{Var}(U))$',
  },
]

export function MeasurementErrorVisualizer() {
  const { values, set } = useParams({ viewMode: 'regression_lines' as ViewMode, noiseSigma: 0.8 })

  const results = useMemo(() => {
    const varX = 1.0
    const varU = Math.pow(values.noiseSigma, 2)
    const reliability = varX / (varX + varU)
    const betaTrue = 1.0
    const betaAttenuated = betaTrue * reliability
    const biasLossPct = (1.0 - reliability) * 100.0

    // For regression lines: plot y across x in [-2.5, 2.5]
    const xGrid = [-2.5, -1.5, -0.5, 0.5, 1.5, 2.5]
    const trueY = xGrid.map((x) => betaTrue * x)
    const observedY = xGrid.map((x) => betaAttenuated * x)

    // For reliability decay: sweep noise sigma [0..2.5]
    const sigmaGrid: number[] = []
    const lambdaCurve: number[] = []
    for (let s = 0.0; s <= 2.5; s += 0.1) {
      sigmaGrid.push(s)
      lambdaCurve.push(1.0 / (1.0 + s * s))
    }

    return {
      xGrid,
      trueY,
      observedY,
      sigmaGrid,
      lambdaCurve,
      betaTrue,
      betaAttenuated,
      reliability,
      biasLossPct,
    }
  }, [values.noiseSigma])

  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          ...(values.viewMode === 'regression_lines'
            ? [
                lines([
                  {
                    name: 'True Latent Relationship ($\\beta = 1.0$)',
                    x: results.xGrid,
                    y: results.trueY,
                    colour: t.tab0,
                    width: 2.5,
                  },
                ]),
                lines([
                  {
                    name: 'Attenuated Observed Regression Line',
                    x: results.xGrid,
                    y: results.observedY,
                    colour: t.tab2,
                    width: 2.5,
                    dash: 'dashed',
                  },
                ]),
              ]
            : [
                lines([
                  {
                    name: 'Reliability Ratio Decay',
                    x: results.sigmaGrid,
                    y: results.lambdaCurve,
                    colour: t.tab0,
                    width: 2.5,
                  },
                ]),
                points([
                  {
                    name: 'Current Operating Point',
                    x: [values.noiseSigma],
                    y: [results.reliability],
                    colour: t.tab1,
                    size: 8,
                  },
                ]),
              ]),
        ],
        {
          figure: fig,
          title: 'Predictive Effect Attenuation vs True Structural Law',
          x: {
            label:
              values.viewMode === 'regression_lines'
                ? 'Observed Predictor $W = X^* + U$'
                : 'Measurement Noise $\\sigma_u$',
            limits: values.viewMode === 'regression_lines' ? [-2.6, 2.6] : [0, 2.6],
          },
          y: {
            label: values.viewMode === 'regression_lines' ? 'Target Outcome $Y$' : 'Reliability Ratio $\\lambda$',
            limits: values.viewMode === 'regression_lines' ? [-2.6, 2.6] : [0, 1.05],
          },
        },
      ),
    [results, values, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Classical Measurement Error and Attenuation Bias (Regression Dilution)"
      caption="Random additive measurement error in features ($W = X^* + U$) attenuates regression coefficients toward zero. Even if a feature has a strong true causal effect ($\beta = 1.0$), high sensor noise dilutes the learned slope, leading models and practitioners to falsely dismiss vital predictors."
      controls={
        <>
          <Select
            label="attenuation perspective"
            value={values.viewMode}
            options={VIEW_MODE_OPTIONS}
            onChange={(v) => set({ viewMode: v })}
          />
          <NumberField
            label="measurement error standard deviation $\sigma_u$ (latent $\sigma_x = 1.0$)"
            value={values.noiseSigma}
            onChange={(v) => set({ noiseSigma: v })}
            min={0.0}
            max={2.0}
            step={0.1}
          />
        </>
      }
      readouts={[
        { label: 'True Latent Effect ($\\beta$)', value: '1.00' },
        {
          label: 'Observed Learned Slope',
          value: `${results.betaAttenuated.toFixed(2)} (${results.biasLossPct.toFixed(0)}% dilution)`,
        },
        { label: 'Reliability Ratio (lambda)', value: `${results.reliability.toFixed(3)}` },
        {
          label: 'Attenuated Attenuation',
          value: results.biasLossPct > 40 ? 'Severe false negative risk' : 'Mild shrinkage',
        },
      ]}
    >
      <ResponsiveChart aspect={2} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
