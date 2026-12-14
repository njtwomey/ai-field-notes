import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'

type AggregationLens = 'dawid_skene' | 'soft_labels' | 'glad_curve'

const AGGREGATION_LENS_OPTIONS: { value: AggregationLens; label: string }[] = [
  { value: 'dawid_skene', label: 'Dawid-Skene Probabilistic Weighting vs Majority Vote' },
  { value: 'soft_labels', label: 'Soft Label Target Distribution (Preserving Ambiguity)' },
  { value: 'glad_curve', label: 'GLAD: Expertise ($\\alpha$) and Instance Difficulty ($\\beta$)' },
]

export function AnnotatorAggregationVisualizer() {
  const { values, set } = useParams({
    aggregationLens: 'dawid_skene' as AggregationLens,
    spammerRate: 0.35,
    difficulty: 1.5,
  })

  const { aggregationLens, spammerRate, difficulty } = values

  const results = useMemo(() => {
    if (aggregationLens === 'dawid_skene') {
      // 5 annotators: A1, A2 (Senior Experts: 95% acc), A3 (Moderate: 75% acc), A4, A5 (Noisy/Spam: 45% acc)
      const raters = [1, 2, 3, 4, 5]
      const individualAcc = [95.0, 94.0, 75.0, 50.0 - spammerRate * 20, 48.0 - spammerRate * 20]

      // Effective weight assigned by Dawid-Skene: log-odds of accuracy
      // w_m = log(p / (1 - p))
      const weights = individualAcc.map((acc) => {
        const p = Math.max(0.1, Math.min(0.99, acc / 100))
        return Math.max(0, Math.log(p / (1 - p)))
      })

      // Majority vote treats all weights as 1.0
      const majWeights = raters.map(() => 1.0)

      return {
        x: raters,
        y: weights,
        baseline: majWeights,
        status1: 'Experts (A1, A2) receive 3.5x higher voting weight than noisy workers',
        status2: spammerRate > 0.4 ? 'Majority vote vulnerable to spammer collusions' : 'Robust consensus achieved',
        alert: 'Dawid-Skene automatically suppresses low-accuracy raters without manual intervention',
      }
    } else if (aggregationLens === 'soft_labels') {
      // Cross-entropy loss profile as model predicted probability p ranges from 0.05 to 0.95
      // Ground truth human distribution is ambiguous: [p_true = 0.60, 1 - p_true = 0.40]
      const pGrid = [5, 15, 25, 35, 45, 55, 60, 65, 75, 85, 95]
      // Hard one-hot loss (forced label 1.0): -log(p)
      const hardLoss = pGrid.map((p) => -Math.log(p / 100))
      // Soft label loss: - (0.6 * log(p) + 0.4 * log(1 - p))
      const softLoss = pGrid.map((p) => {
        const prob = p / 100
        return -(0.6 * Math.log(prob) + 0.4 * Math.log(1 - prob))
      })

      return {
        x: pGrid,
        y: softLoss,
        baseline: hardLoss,
        status1: 'Minimum soft loss achieved at p = 0.60 (Perfect Calibration)',
        status2: 'Hard label forces model to p = 1.0 (Overconfident memorization)',
        alert: 'Soft labels encourage calibrated output probabilities matching human disagreement',
      }
    } else {
      // GLAD logistic curve: P(correct) = 1 / (1 + exp(-alpha * beta))
      // Sweep expertise alpha from -2 to +4 across the given difficulty beta
      const alphaGrid = [-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]
      const pCorrect = alphaGrid.map((a) => {
        const val = 1 / (1 + Math.exp(-a * difficulty))
        return val * 100
      })
      const randomLine = alphaGrid.map(() => 50.0)

      return {
        x: alphaGrid,
        y: pCorrect,
        baseline: randomLine,
        status1: `Difficulty β = ${difficulty.toFixed(1)}`,
        status2:
          difficulty > 2.0 ? 'Steep sigmoid: Expertise dominates performance' : 'Flat sigmoid: High inherent ambiguity',
        alert: 'GLAD decouples worker expertise from item-level difficulty',
      }
    }
  }, [aggregationLens, spammerRate, difficulty])

  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'Dawid-Skene Weight / Soft Loss Profile', x: results.x, y: results.y, colour: t.tab0, width: 2.5 },
          ]),
          lines([
            {
              name: 'Unweighted Majority Vote / Hard One-Hot Loss',
              x: results.x,
              y: results.baseline,
              colour: t.tab2,
              width: 1.8,
              dash: 'dashed',
            },
          ]),
          points([{ name: 'Operating Diagnostic Point', x: results.x, y: results.y, colour: t.tab1, size: 7 }]),
        ],
        {
          figure: fig,
          title: 'Aggregation Diagnostic Profile',
          x: {
            label:
              aggregationLens === 'dawid_skene'
                ? 'Annotator Identifier (1-2: Senior Experts, 3: Average, 4-5: Noisy Crowd)'
                : aggregationLens === 'soft_labels'
                  ? 'Model Predicted Probability for Class 1 (%)'
                  : 'Annotator Expertise Score ($\\alpha$)',
            limits:
              aggregationLens === 'dawid_skene'
                ? [0.5, 5.5]
                : aggregationLens === 'soft_labels'
                  ? [0, 100]
                  : [-2.2, 4.2],
          },
          y: {
            label:
              aggregationLens === 'dawid_skene'
                ? 'Inferred Voting Weight $w_m = \\ln(p / (1 - p))$'
                : aggregationLens === 'soft_labels'
                  ? 'Cross-Entropy Training Loss'
                  : 'Probability of Correct Annotation (%)',
            limits:
              aggregationLens === 'dawid_skene' ? [0, 4.0] : aggregationLens === 'soft_labels' ? [0.4, 3.2] : [0, 105],
          },
        },
      ),
    [results, aggregationLens, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Annotator Aggregation & Consensus Modeling Explorer"
      caption="Three views, chosen with the selector, each drawn from illustrative values. Dawid-Skene: the voting weight $\ln(p / (1 - p))$ that each of five annotators receives from its accuracy $p$ (blue line, orange markers) against the equal weight of a majority vote (green, dashed); a larger noisy fraction lowers the accuracy, and so the weight, of the two noisy annotators. Soft labels: the cross-entropy against a soft label of 60% for class 1 (blue), lowest at a predicted probability of 60%, and against the hard label (green, dashed), which keeps falling towards 100%. GLAD: the probability of a correct annotation against annotator expertise $\alpha$ (blue), a sigmoid that steepens with the difficulty field $\beta$, against chance at 50% (green, dashed)."
      controls={
        <>
          <Select
            label="aggregation mechanism"
            value={values.aggregationLens}
            options={AGGREGATION_LENS_OPTIONS}
            onChange={(v) => set({ aggregationLens: v })}
          />
          <NumberField
            label="noisy crowd rater fraction in pool"
            value={values.spammerRate}
            onChange={(v) => set({ spammerRate: v })}
            min={0.1}
            max={0.8}
            step={0.05}
          />
          <NumberField
            label="instance intrinsic difficulty ($\beta$)"
            value={values.difficulty}
            onChange={(v) => set({ difficulty: v })}
            min={0.2}
            max={3.0}
            step={0.2}
          />
        </>
      }
      readouts={[
        { label: 'Primary Diagnostic', value: results.status1 },
        { label: 'Aggregation Behavior', value: results.status2 },
        { label: 'Theoretical Insight', value: results.alert },
      ]}
    >
      <ResponsiveChart aspect={2} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
