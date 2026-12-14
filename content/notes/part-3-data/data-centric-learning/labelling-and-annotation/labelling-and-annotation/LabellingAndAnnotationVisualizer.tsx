import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'

type Strategy = 'economics' | 'active_learning' | 'dawid_skene'

const STRATEGY_OPTIONS: { value: Strategy; label: string }[] = [
  { value: 'active_learning', label: 'Active Learning (Uncertainty Sampling Efficiency)' },
  { value: 'economics', label: 'Label Economics (Quality vs Cost per Strategy)' },
  { value: 'dawid_skene', label: 'Dawid-Skene Aggregation vs Majority Vote' },
]

export function LabellingAndAnnotationVisualizer() {
  const { values, set } = useParams({
    strategy: 'active_learning' as Strategy,
    labelBudget: 2000,
    annotatorNoise: 0.15,
  })

  const { strategy, labelBudget, annotatorNoise } = values

  const results = useMemo(() => {
    if (strategy === 'active_learning') {
      // Accuracy vs Number of Labeled Examples (N = 500 to 5000)
      const samples = [500, 1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500, 5000]
      // Active learning saturates much faster
      const activeAcc = samples.map((n) => 95.0 - 45.0 * Math.exp(-n / 1000))
      // Random sampling scales slowly
      const randomAcc = samples.map((n) => 95.0 - 45.0 * Math.exp(-n / 2500))

      const currentActive = 95.0 - 45.0 * Math.exp(-labelBudget / 1000)
      const currentRandom = 95.0 - 45.0 * Math.exp(-labelBudget / 2500)

      return {
        x: samples,
        y: activeAcc,
        baseline: randomAcc,
        activeVal: currentActive,
        randomVal: currentRandom,
        gain: currentActive - currentRandom,
      }
    } else if (strategy === 'economics') {
      // 4 annotation strategies:
      // 1: Unassisted 1x Human (Cost 1.0x, Accuracy 82%)
      // 2: 3x Human Majority Vote (Cost 3.0x, Accuracy 91%)
      // 3: Model-Assisted Pre-label (Cost 1.4x, Accuracy 93%)
      // 4: Active Learning + Adjudication (Cost 1.8x, Accuracy 96%)
      const xIdx = [1, 2, 3, 4]
      const costScores = [1.0, 3.0, 1.4, 1.8]
      const qualityScores = [82.0, 91.0, 93.0, 96.0]

      return {
        x: xIdx,
        y: qualityScores,
        baseline: costScores.map((c) => c * 30), // scaled cost line
        activeVal: 96.0,
        randomVal: 82.0,
        gain: 14.0,
      }
    } else {
      // Dawid-Skene accuracy vs Majority Voting as crowd noise increases
      const noiseGrid = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45]
      // Majority vote accuracy for 3 raters: P(at least 2 correct) = 3p^2(1-p) + p^3 where p = 1 - noise
      const majAcc = noiseGrid.map((err) => {
        const p = 1 - err
        return (3 * p * p * (1 - p) + p * p * p) * 100
      })
      // Dawid-Skene models individual confusions; outperforms majority vote by 3-8% at high noise
      const dsAcc = noiseGrid.map((err) => {
        const p = 1 - err
        const base = 3 * p * p * (1 - p) + p * p * p
        return Math.min(99.5, base + 0.08 * Math.sqrt(err)) * 100
      })

      const currentNoiseIdx = Math.round((annotatorNoise - 0.05) / 0.05)
      const curDS = dsAcc[currentNoiseIdx] || 90.0
      const curMaj = majAcc[currentNoiseIdx] || 85.0

      return {
        x: noiseGrid.map((n) => n * 100),
        y: dsAcc,
        baseline: majAcc,
        activeVal: curDS,
        randomVal: curMaj,
        gain: curDS - curMaj,
      }
    }
  }, [strategy, labelBudget, annotatorNoise])

  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name:
                strategy === 'active_learning'
                  ? 'Active Learning Curve'
                  : strategy === 'dawid_skene'
                    ? 'Dawid-Skene Aggregation'
                    : 'Quality Metric',
              x: results.x,
              y: results.y,
              colour: t.tab0,
              width: 2.5,
            },
          ]),
          lines([
            {
              name:
                strategy === 'active_learning'
                  ? 'Uniform Random Sampling'
                  : strategy === 'dawid_skene'
                    ? 'Majority Vote Baseline'
                    : 'Cost Scale',
              x: results.x,
              y: results.baseline,
              colour: t.tab2,
              width: 1.8,
              dash: 'dashed',
            },
          ]),
          points([
            {
              name: 'Operating Point',
              x: [strategy === 'active_learning' ? labelBudget : strategy === 'dawid_skene' ? annotatorNoise * 100 : 4],
              y: [results.activeVal],
              colour: t.tab1,
              size: 8,
            },
          ]),
        ],
        {
          figure: fig,
          title: 'Annotation Strategy Profile',
          x: {
            label:
              strategy === 'active_learning'
                ? 'Number of Human Labels Acquired'
                : strategy === 'economics'
                  ? 'Workflow (1: 1x Human, 2: 3x Crowd Vote, 3: Model-Assisted, 4: Active + Adjudication)'
                  : 'Individual Annotator Error Rate (%)',
            limits: strategy === 'active_learning' ? [400, 5100] : strategy === 'economics' ? [0.5, 4.5] : [4, 46],
          },
          y: {
            label: strategy === 'economics' ? 'Consensus Accuracy (%) / Cost Scale' : 'Model Validation Accuracy (%)',
            limits: strategy === 'economics' ? [60, 102] : [50, 100],
          },
        },
      ),
    [results, strategy, labelBudget, annotatorNoise, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Data Annotation Architecture & Efficiency Explorer"
      caption="Three views, chosen with the selector, each drawn from illustrative curves; an orange marker shows the chosen setting. Active learning: accuracy against the number of labels for uncertainty sampling (blue) and uniform random sampling (green, dashed). Label economics: the label quality of four workflows, from one human label to active learning with adjudication (blue), and their relative cost scaled by 30 (green, dashed). Aggregation: the accuracy of the consensus of three annotators against each annotator's error rate, for Dawid-Skene (blue) and majority vote (green, dashed)."
      controls={
        <>
          <Select
            label="annotation evaluation lens"
            value={values.strategy}
            options={STRATEGY_OPTIONS}
            onChange={(v) => set({ strategy: v })}
          />
          <NumberField
            label="annotated sample count budget"
            value={values.labelBudget}
            onChange={(v) => set({ labelBudget: v })}
            min={500}
            max={5000}
            step={500}
            integer
          />
          <NumberField
            label="annotator error rate (1 - accuracy)"
            value={values.annotatorNoise}
            onChange={(v) => set({ annotatorNoise: v })}
            min={0.05}
            max={0.45}
            step={0.05}
          />
        </>
      }
      readouts={[
        ...(strategy === 'active_learning'
          ? [
              { label: 'Active Learning Accuracy', value: `${results.activeVal.toFixed(1)}%` },
              { label: 'Random Baseline Accuracy', value: `${results.randomVal.toFixed(1)}%` },
              {
                label: (
                  <>
                    <span
                      aria-hidden
                      className="mr-1.5 inline-block size-2 rounded-full"
                      style={{ background: t.tab0 }}
                    />
                    Sample Efficiency Gain
                  </>
                ),
                value: `+${results.gain.toFixed(1)}% pts`,
              },
            ]
          : []),
        ...(strategy === 'economics'
          ? [
              { label: 'Top Strategy Quality', value: '96.0% (Active + Adjudication)' },
              { label: 'Cost Optimization', value: 'Model-assisted pre-labeling halves multi-annotator cost' },
            ]
          : []),
        ...(strategy === 'dawid_skene'
          ? [
              { label: 'Dawid-Skene Consensus', value: `${results.activeVal.toFixed(1)}% accuracy` },
              { label: 'Simple Majority Vote', value: `${results.randomVal.toFixed(1)}% accuracy` },
              { label: 'Aggregation Advantage', value: `+${results.gain.toFixed(1)}% pts` },
            ]
          : []),
      ]}
    >
      <ResponsiveChart aspect={2} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
