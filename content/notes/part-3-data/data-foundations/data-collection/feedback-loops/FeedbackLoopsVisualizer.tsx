import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'

type FeedbackMode = 'exposure_share' | 'catalog_entropy'

const FEEDBACK_MODE_OPTIONS: { value: FeedbackMode; label: string }[] = [
  { value: 'exposure_share', label: 'Category A Exposure Concentration (%) over Retraining Rounds' },
  { value: 'catalog_entropy', label: 'Catalog Diversity Entropy $H(p) = -\\sum p \\log_2 p$' },
]

export function FeedbackLoopsVisualizer() {
  const { values, set } = useParams({ feedbackMode: 'exposure_share' as FeedbackMode, explorationEpsilon: 0.05 })

  const results = useMemo(() => {
    // 10 retraining rounds / epochs
    const rounds = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    const eps = values.explorationEpsilon

    // Initial slight exposure advantage: p_A = 0.55
    let currentShare = 0.55
    const shareCurve: number[] = []
    const entropyCurve: number[] = []

    rounds.forEach(() => {
      shareCurve.push(currentShare * 100.0)

      // Shannon entropy between Category A and B
      const pA = Math.max(0.001, Math.min(0.999, currentShare))
      const pB = 1.0 - pA
      const entropy = -(pA * Math.log2(pA) + pB * Math.log2(pB))
      entropyCurve.push(entropy)

      // Next round update:
      // Without exploration (eps=0), p_next = p^1.4 / (p^1.4 + (1-p)^1.4) (positive feedback runaway!)
      // With exploration, (1 - eps) * runaway + eps * 0.5
      const runawayP =
        Math.pow(currentShare, 1.45) / (Math.pow(currentShare, 1.45) + Math.pow(1.0 - currentShare, 1.45))
      currentShare = (1.0 - eps) * runawayP + eps * 0.5
    })

    const finalShare = shareCurve[shareCurve.length - 1]
    const finalEntropy = entropyCurve[entropyCurve.length - 1]
    const isDegenerate = finalShare > 85.0

    const baselineBalanced = rounds.map(() => 50.0)

    return {
      rounds,
      shareCurve,
      entropyCurve,
      baselineBalanced,
      finalShare,
      finalEntropy,
      isDegenerate,
      plotY: values.feedbackMode === 'exposure_share' ? shareCurve : entropyCurve,
    }
  }, [values.explorationEpsilon, values.feedbackMode])

  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'Model Exposure Trajectory', x: results.rounds, y: results.plotY, colour: t.tab0, width: 2.5 },
          ]),
          ...(values.feedbackMode === 'exposure_share'
            ? [
                lines([
                  {
                    name: 'Balanced Organic Ground Truth (50%)',
                    x: results.rounds,
                    y: results.baselineBalanced,
                    colour: t.tab2,
                    width: 2,
                    dash: 'dashed',
                  },
                ]),
              ]
            : []),
          points([{ name: 'Retraining Epochs', x: results.rounds, y: results.plotY, colour: t.tab1, size: 7 }]),
        ],
        {
          figure: fig,
          title: 'Compounding Feedback Dynamics Across Deployment Cycles',
          x: { label: 'Model Retraining Iteration Round (1 to 10)', limits: [0.8, 10.2] },
          y: {
            label:
              values.feedbackMode === 'exposure_share'
                ? 'Favored Category Exposure Share (%)'
                : 'Shannon Diversity Entropy (Bits)',
            limits: values.feedbackMode === 'exposure_share' ? [45, 100] : [0, 1.05],
          },
        },
      ),
    [results, values, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Runaway Feedback Loops and Performative Distribution Shift"
      caption="Two categories, A and B, start with exposure shares of 55% and 45%. Each retraining round sharpens A's share $p$ to $p^{1.45} / (p^{1.45} + (1 - p)^{1.45})$ and then mixes in a fraction $\epsilon$ of uniform exploration. The selector shows either A's share of exposure over ten rounds (blue line, orange markers) against the balanced 50% (green, dashed), or the Shannon entropy of the two shares in bits. At the default $\epsilon = 0.05$ A's share reaches 94% by round 10; at $\epsilon = 0.2$ it stays below 70%, and at $\epsilon = 0.3$ it stays near 55%."
      controls={
        <>
          <Select
            label="feedback dynamic"
            value={values.feedbackMode}
            options={FEEDBACK_MODE_OPTIONS}
            onChange={(v) => set({ feedbackMode: v })}
          />
          <NumberField
            label="randomized exploration injection rate $\epsilon$"
            value={values.explorationEpsilon}
            onChange={(v) => set({ explorationEpsilon: v })}
            min={0.0}
            max={0.25}
            step={0.01}
          />
        </>
      }
      readouts={[
        { label: 'Initial Exposure', value: '55.0% Category A' },
        {
          label: 'Round 10 Exposure',
          value: `${results.finalShare.toFixed(1)}% (${results.isDegenerate ? 'Runaway Monoculture!' : 'Stabilized Pluralism'})`,
        },
        { label: 'Catalog Diversity', value: `${results.finalEntropy.toFixed(2)} bits (Max = 1.00)` },
        {
          label: 'Exploration Status',
          value:
            values.explorationEpsilon > 0.08
              ? 'Active exploration prevents runaway'
              : 'Vulnerable to feedback collapse',
        },
      ]}
    >
      <ResponsiveChart aspect={2} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
