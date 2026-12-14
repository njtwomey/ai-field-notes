import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'

type UnawarenessPolicyOption = 'blind' | 'aware_penalized' | 'naive_aware'

const UNAWARENESS_POLICY_OPTIONS: { value: UnawarenessPolicyOption; label: string }[] = [
  { value: 'blind', label: 'Blind Model (Protected attribute A removed: "Fairness through Unawareness")' },
  { value: 'naive_aware', label: 'Unconstrained Model (A included directly as explicit predictor)' },
  {
    value: 'aware_penalized',
    label: 'Aware Penalized Model (A used during training to enforce demographic parity)',
  },
]

export function ProxyAttributesVisualizer() {
  const { values, set } = useParams({ unawarenessPolicy: 'blind' as UnawarenessPolicyOption, proxyCorrelation: 0.7 })

  const results = useMemo(() => {
    const rhoGrid: number[] = []
    const diGrid: number[] = []

    // Base true qualification difference or historical disparity between groups
    const baseDisparity = 0.4

    for (let r = 0.0; r <= 0.95; r += 0.05) {
      rhoGrid.push(r)
      let di = 1.0
      if (values.unawarenessPolicy === 'aware_penalized') {
        // Active mitigation maintains near parity across all correlation levels
        di = Math.max(0.85, 1.0 - 0.1 * r)
      } else if (values.unawarenessPolicy === 'blind') {
        // When blind, proxy correlation reconstructs A: disparity scales with r^2
        const leak = r * r * baseDisparity
        const p1 = 0.8
        const p0 = Math.max(0.1, p1 - leak)
        di = p0 / p1
      } else {
        // Direct inclusion leaks maximum disparity regardless of proxy
        const leak = baseDisparity
        const p1 = 0.8
        const p0 = p1 - leak
        di = p0 / p1
      }
      diGrid.push(di)
    }

    const currentRho = values.proxyCorrelation
    let currentDi = 1.0
    if (values.unawarenessPolicy === 'aware_penalized') {
      currentDi = Math.max(0.85, 1.0 - 0.1 * currentRho)
    } else if (values.unawarenessPolicy === 'blind') {
      const leak = currentRho * currentRho * baseDisparity
      const p1 = 0.8
      const p0 = Math.max(0.1, p1 - leak)
      currentDi = p0 / p1
    } else {
      const p1 = 0.8
      const p0 = p1 - baseDisparity
      currentDi = p0 / p1
    }

    const proxyR2 = currentRho * currentRho
    const fourFifthsCompliant = currentDi >= 0.8

    return {
      rhoGrid,
      diGrid,
      currentRho,
      currentDi,
      proxyR2,
      fourFifthsCompliant,
    }
  }, [values.unawarenessPolicy, values.proxyCorrelation])

  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'disparate impact curve',
              x: results.rhoGrid,
              y: results.diGrid,
              colour: results.fourFifthsCompliant ? t.tab0 : t.tab1,
              width: 2.5,
            },
          ]),
          points([
            {
              name: 'current proxy operating point',
              x: [results.currentRho],
              y: [results.currentDi],
              colour: results.fourFifthsCompliant ? t.tab0 : t.tab1,
              size: 6,
            },
          ]),
        ],
        {
          figure: fig,
          title: 'Disparate impact ratio as proxy correlation rises',
          x: {
            label: 'correlation $\\rho = \\operatorname{Corr}(X_{\\text{proxy}}, A)$',
            limits: [0, 1] as [number, number],
          },
          y: {
            label: 'disparate impact ratio $P(Y = 1 \\mid A = 0) / P(Y = 1 \\mid A = 1)$',
            limits: [0.4, 1.05] as [number, number],
          },
        },
      ),
    [results, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Fairness through unawareness versus proxy feature leakage"
      caption="Evaluating the fallacy of 'fairness through unawareness'. Merely deleting protected attribute $A$ from training data fails to prevent discriminatory impact if remaining features $X_{\text{proxy}}$ correlate with $A$ (e.g. ZIP code, education history, credit tier). As proxy correlation $\rho$ rises, a blind model reconstructs $A$ with coefficient of determination $R^2 = \rho^2$, driving the disparate impact ratio below the US EEOC four-fifths threshold (0.80). Paradoxically, enforcing fair treatment requires collecting $A$ to audit and constrain demographic parity."
      controls={
        <>
          <Select
            label="training regime"
            value={values.unawarenessPolicy}
            options={UNAWARENESS_POLICY_OPTIONS}
            onChange={(v) => set({ unawarenessPolicy: v })}
          />
          <NumberField
            label="correlation $\rho$ between proxy feature $X_{\text{proxy}}$ and protected attribute $A$"
            value={values.proxyCorrelation}
            onChange={(v) => set({ proxyCorrelation: v })}
            min={0.0}
            max={0.95}
            step={0.05}
          />
        </>
      }
      readouts={[
        {
          label: 'disparate impact ratio',
          value: `${results.currentDi.toFixed(2)} (${results.currentDi >= 0.8 ? 'Compliant' : 'Adverse Impact'})`,
        },
        {
          label: 'proxy reconstructibility (R²)',
          value: `${(results.proxyR2 * 100).toFixed(1)}% of A variance explained`,
        },
        {
          label: 'EEOC four-fifths rule',
          value: results.fourFifthsCompliant ? 'Passed (DI ≥ 0.80)' : 'Violated (DI < 0.80)',
        },
      ]}
    >
      <ResponsiveChart aspect={2} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
