import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'

type EstimatorMode = 'naive_observational' | 'ips_debiased'

const ESTIMATOR_MODE_OPTIONS: { value: EstimatorMode; label: string }[] = [
  {
    value: 'naive_observational',
    label: 'Naive Observational Difference $\\mathbb{E}[Y \\mid A=1] - \\mathbb{E}[Y \\mid A=0]$',
  },
  { value: 'ips_debiased', label: 'Causal Inverse Propensity Weighted (IPS / Doubly Robust)' },
]

export function ObservationalLoggedDataVisualizer() {
  const { values, set } = useParams({ estimatorMode: 'naive_observational' as EstimatorMode, confoundingSeverity: 0.7 })

  const results = useMemo(() => {
    // 10 user strata with baseline severity X in [1..10]
    // Baseline outcome: Y0 = 2.0 * X
    // True treatment effect: tau = -4.0 (treatment lowers outcome by 4.0 units)
    // Y1 = Y0 + tau = 2.0 * X - 4.0
    const xGrid = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    const gamma = values.confoundingSeverity

    const propensities: number[] = []
    let treatedWeightedY = 0
    let controlWeightedY = 0
    let totalTreatedW = 0
    let totalControlW = 0

    let treatedRawY = 0
    let controlRawY = 0
    let totalTreatedCount = 0
    let totalControlCount = 0

    xGrid.forEach((x) => {
      // Propensity to treat increases with baseline severity:
      // When gamma = 0, p = 0.5 (randomized trial)
      const logit = gamma * (x - 5.5)
      const p = 1.0 / (1.0 + Math.exp(-logit))
      propensities.push(p)

      const y0 = 2.0 * x
      const y1 = y0 - 4.0 // true causal effect is -4.0

      // In expectation across large cohort at severity x:
      // p individuals get treatment A=1, (1-p) get control A=0
      treatedRawY += p * y1
      totalTreatedCount += p

      controlRawY += (1 - p) * y0
      totalControlCount += 1 - p

      // IPS weighting: weight treated by 1/p, control by 1/(1-p)
      treatedWeightedY += (p * y1) / Math.max(0.02, p)
      totalTreatedW += p / Math.max(0.02, p)

      controlWeightedY += ((1 - p) * y0) / Math.max(0.02, 1 - p)
      totalControlW += (1 - p) / Math.max(0.02, 1 - p)
    })

    const meanTreatedObs = treatedRawY / Math.max(0.001, totalTreatedCount)
    const meanControlObs = controlRawY / Math.max(0.001, totalControlCount)
    const naiveATE = meanTreatedObs - meanControlObs

    const meanTreatedIPS = treatedWeightedY / Math.max(0.001, totalTreatedW)
    const meanControlIPS = controlWeightedY / Math.max(0.001, totalControlW)
    const ipsATE = meanTreatedIPS - meanControlIPS

    const trueATE = -4.0
    const estimatedATE = values.estimatorMode === 'naive_observational' ? naiveATE : ipsATE
    const signFlip = estimatedATE > 0 && trueATE < 0

    return {
      xGrid,
      propensities,
      trueATE,
      estimatedATE,
      naiveATE,
      ipsATE,
      signFlip,
    }
  }, [values.confoundingSeverity, values.estimatorMode])

  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'Logging Policy Propensity $\\pi_0(A=1 \\mid X)$',
              x: results.xGrid,
              y: results.propensities,
              colour: t.tab0,
              width: 2.5,
            },
          ]),
          points([
            { name: 'Strata Propensity Points', x: results.xGrid, y: results.propensities, colour: t.tab1, size: 7 },
          ]),
        ],
        {
          figure: fig,
          title: 'Logging Policy Treatment Probability by Severity',
          x: { label: 'Baseline Severity / Risk Score $X$ (1 to 10)', limits: [0.8, 10.2] },
          y: { label: 'Treatment Assignment Propensity $P(A=1 \\mid X)$', limits: [0, 1.05] },
        },
      ),
    [results, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Observational Confounding and Counterfactual Causal Adjustment"
      caption="A logging policy treats a unit with probability $\pi_0(A = 1 \mid X)$, rising with its severity score $X$ from 1 to 10 at a rate set by the confounding strength $\gamma$ (blue line, orange markers). The outcome is $2X$ without treatment and $2X - 4$ with it, so the true effect is $-4$, a benefit. Because sicker units are treated more often, the naive difference of means is $+3.7$ at the default $\gamma = 0.7$, the wrong sign, and it changes sign once $\gamma$ passes about 0.25; inverse propensity scoring (IPS) recovers $-4$. The estimator choice changes only the readouts."
      controls={
        <>
          <Select
            label="estimation strategy"
            value={values.estimatorMode}
            options={ESTIMATOR_MODE_OPTIONS}
            onChange={(v) => set({ estimatorMode: v })}
          />
          <NumberField
            label="logging policy confounding strength $\gamma$ (assignment bias)"
            value={values.confoundingSeverity}
            onChange={(v) => set({ confoundingSeverity: v })}
            min={0.0}
            max={1.2}
            step={0.1}
          />
        </>
      }
      readouts={[
        { label: 'True Causal ATE', value: '-4.00 (Beneficial)' },
        {
          label: 'Estimated Effect',
          value: `${results.estimatedATE > 0 ? '+' : ''}${results.estimatedATE.toFixed(2)} (${results.signFlip ? 'Spurious Sign Inversion!' : 'Unbiased'})`,
        },
        {
          label: 'Confounding Bias',
          value: `${Math.abs(results.estimatedATE - results.trueATE).toFixed(2)} units distortion`,
        },
        {
          label: 'Randomization Status',
          value: values.confoundingSeverity < 0.1 ? 'Unconfounded RCT' : 'Confounded Logging Policy',
        },
      ]}
    >
      <ResponsiveChart aspect={2} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
