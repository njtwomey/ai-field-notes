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

// Ten strata with severity X = 1..10. Outcome Y0 = 2X without treatment and Y1 = 2X - 4 with it.
const TRUE_ATE = -4.0

/** Logging-policy propensity to treat at severity x; gamma = 0 is a randomised trial. */
function propensity(gamma: number, x: number): number {
  return 1.0 / (1.0 + Math.exp(-gamma * (x - 5.5)))
}

/** Expected effect estimate over a large cohort spread evenly over the ten strata. */
function estimate(gamma: number, mode: EstimatorMode): number {
  let treatedY = 0
  let treatedW = 0
  let controlY = 0
  let controlW = 0
  for (let x = 1; x <= 10; x++) {
    const p = propensity(gamma, x)
    const y0 = 2.0 * x
    const y1 = y0 + TRUE_ATE
    // Naive: each arm averaged as observed. IPS: treated weighted by 1/p, control by 1/(1 - p).
    const wTreated = mode === 'ips_debiased' ? p / Math.max(0.02, p) : p
    const wControl = mode === 'ips_debiased' ? (1 - p) / Math.max(0.02, 1 - p) : 1 - p
    treatedY += wTreated * y1
    treatedW += wTreated
    controlY += wControl * y0
    controlW += wControl
  }
  return treatedY / Math.max(0.001, treatedW) - controlY / Math.max(0.001, controlW)
}

export function ObservationalLoggedDataVisualizer() {
  const { values, set } = useParams({ estimatorMode: 'naive_observational' as EstimatorMode, confoundingSeverity: 0.7 })

  const results = useMemo(() => {
    const xGrid = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    const gamma = values.confoundingSeverity
    const propensities = xGrid.map((x) => propensity(gamma, x))
    const trueATE = TRUE_ATE
    const naiveATE = estimate(gamma, 'naive_observational')
    const ipsATE = estimate(gamma, 'ips_debiased')
    const estimatedATE = values.estimatorMode === 'naive_observational' ? naiveATE : ipsATE
    const signFlip = estimatedATE > 0 && trueATE < 0

    // The chosen estimator's effect estimate across confounding strengths
    const gammaGrid = Array.from({ length: 61 }, (_, i) => i * 0.02)
    const sweep = gammaGrid.map((g) => estimate(g, values.estimatorMode))

    return {
      xGrid,
      propensities,
      trueATE,
      estimatedATE,
      naiveATE,
      ipsATE,
      signFlip,
      gammaGrid,
      sweep,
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

  const buildEstimate = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'true effect $-4$',
              x: [0, 1.2],
              y: [results.trueATE, results.trueATE],
              colour: t.muted,
              width: 1.5,
              dash: 'dashed',
            },
            {
              name: values.estimatorMode === 'naive_observational' ? 'naive difference of means' : 'IPS estimate',
              x: results.gammaGrid,
              y: results.sweep,
              colour: values.estimatorMode === 'naive_observational' ? t.tab3 : t.tab2,
              width: 2.5,
            },
          ]),
          points([
            {
              name: 'chosen $\\gamma$',
              x: [values.confoundingSeverity],
              y: [results.estimatedATE],
              colour: t.fg,
              symbol: 'diamond',
              size: 10,
            },
          ]),
        ],
        {
          figure: fig,
          title: 'Effect estimate against confounding',
          x: { label: 'confounding strength $\\gamma$', limits: [0, 1.2] },
          y: { label: 'estimated effect', limits: [-6, 6] },
        },
      ),
    [results, values.estimatorMode, values.confoundingSeverity, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Observational Confounding and Counterfactual Causal Adjustment"
      caption="A logging policy treats a unit with probability $\pi_0(A = 1 \mid X)$, rising with its severity score $X$ from 1 to 10 at a rate set by the confounding strength $\gamma$ (left: blue line, orange markers). The outcome is $2X$ without treatment and $2X - 4$ with it, so the true effect is $-4$, a benefit. Because sicker units are treated more often, the naive difference of means is $+3.7$ at the default $\gamma = 0.7$, the wrong sign, and it changes sign once $\gamma$ passes about 0.25; inverse propensity scoring (IPS) recovers $-4$. The right panel draws the chosen estimator's estimate against $\gamma$ (amber for the naive difference, green for IPS) with the true effect dashed and an ink diamond at the chosen $\gamma$."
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
        { label: 'True Causal ATE', value: `${results.trueATE.toFixed(2)} (Beneficial)` },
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
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart aspect={1.3} build={build} />
        <ResponsiveChart aspect={1.3} build={buildEstimate} />
      </div>
    </FigureFrame>
  )
}
