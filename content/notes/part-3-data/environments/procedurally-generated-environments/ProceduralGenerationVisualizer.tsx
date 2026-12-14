import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'

type Regularization = 'vanilla_impala' | 'augmented_regularized'

const REGULARIZATION_OPTIONS: { value: Regularization; label: string }[] = [
  { value: 'augmented_regularized', label: 'Data augmentation + L2 weight decay (Crop / Cutout)' },
  { value: 'vanilla_impala', label: 'Vanilla Impala CNN (prone to level memorization)' },
]

export function ProceduralGenerationVisualizer() {
  const { values: state, set } = useParams({
    numTrainingLevels: 50,
    regularization: 'vanilla_impala' as Regularization,
  })

  const results = useMemo(() => {
    // Generate generalization curves across level count K in [10, 500]
    const kGrid: number[] = []
    const trainScores: number[] = []
    const testScores: number[] = []

    for (let k = 10; k <= 500; k += 20) {
      kGrid.push(k)

      let train = 0
      let test = 0

      if (state.regularization === 'vanilla_impala') {
        // Vanilla memorizes small K easily
        train = Math.min(9.8, 9.8 - 0.5 * Math.exp(-k / 50))
        // Test generalizes poorly for small K, rises slowly as K -> 500
        test = 9.2 / (1 + Math.exp(-(k - 180) / 75))
      } else {
        // Augmented regularizer reduces training memorization but boosts test generalization
        train = Math.min(9.2, 8.8 + 0.4 * (1 - Math.exp(-k / 80)))
        test = 8.8 / (1 + Math.exp(-(k - 100) / 60))
      }

      trainScores.push(train)
      testScores.push(test)
    }

    // Current point evaluated at selected slider value
    const K = state.numTrainingLevels
    let currentTrain = 0
    let currentTest = 0

    if (state.regularization === 'vanilla_impala') {
      currentTrain = Math.min(9.8, 9.8 - 0.5 * Math.exp(-K / 50))
      currentTest = 9.2 / (1 + Math.exp(-(K - 180) / 75))
    } else {
      currentTrain = Math.min(9.2, 8.8 + 0.4 * (1 - Math.exp(-K / 80)))
      currentTest = 8.8 / (1 + Math.exp(-(K - 100) / 60))
    }

    const genGap = currentTrain - currentTest

    let diagnosis = 'Severe Memorization (Overfitting)'
    if (genGap < 1.0) {
      diagnosis = 'Robust Generalization'
    } else if (genGap < 2.5) {
      diagnosis = 'Moderate Generalization Gap'
    }

    return {
      kGrid,
      trainScores,
      testScores,
      currentK: K,
      currentTrain,
      currentTest,
      genGap,
      diagnosis,
    }
  }, [state.numTrainingLevels, state.regularization])

  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'training level performance (memorized)',
              x: results.kGrid,
              y: results.trainScores,
              colour: t.tab0,
              width: 2.5,
            },
          ]),
          lines([
            {
              name: 'unseen test level performance (generalization)',
              x: results.kGrid,
              y: results.testScores,
              colour: t.tab1,
              width: 2.5,
            },
          ]),
          points([
            {
              name: 'current operating point (training)',
              x: [results.currentK],
              y: [results.currentTrain],
              colour: t.tab0,
              size: 6,
            },
          ]),
          points([
            {
              name: 'current operating point (test)',
              x: [results.currentK],
              y: [results.currentTest],
              colour: t.tab1,
              size: 6,
            },
          ]),
        ],
        {
          figure: fig,
          title: 'Training score vs unseen test score as a function of training seeds',
          x: { label: 'training set diversity: number of unique procedural seeds $K$', limits: [0, 500] },
          y: { label: 'mean benchmark score (max 10.0)', limits: [0, 10.5] },
        },
      ),
    [results, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Procedural generation in reinforcement learning: training seeds versus generalization gap"
      caption="Mean score on the training levels (blue) and on unseen test levels (orange) against the number $K$ of procedurally generated training levels, from illustrative curves; the markers show the chosen $K$. Without regularisation, a policy trained on 50 levels scores 9.6 on them by memorising their layouts but 1.4 on new ones, and its test score passes 8 only beyond about 320 levels. With data augmentation and weight decay the training score is slightly lower, the test score rises sooner, and the gap stays below 2 points from 200 levels on."
      controls={
        <>
          <NumberField
            label="training level seed count ($K$ levels)"
            value={state.numTrainingLevels}
            onChange={(v) => set({ numTrainingLevels: v })}
            min={10}
            max={500}
            step={20}
            integer
          />
          <Select
            label="training regularization"
            value={state.regularization}
            options={REGULARIZATION_OPTIONS}
            onChange={(v) => set({ regularization: v })}
          />
        </>
      }
      readouts={[
        { label: 'training set score', value: results.currentTrain.toFixed(2) },
        { label: 'unseen test score', value: results.currentTest.toFixed(2) },
        { label: 'generalization gap (Δ)', value: results.genGap.toFixed(2) },
        { label: 'generalization status', value: results.diagnosis },
      ]}
    >
      <ResponsiveChart aspect={2} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
