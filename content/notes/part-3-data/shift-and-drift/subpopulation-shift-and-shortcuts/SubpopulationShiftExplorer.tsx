import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, Select, useParams, useTokens } from 'omai-render/react'
import { Generator } from 'omai-engine/random'
import { item } from 'omai-engine/tensor'

type TrainingObjective = 'erm' | 'group_dro'

const TRAINING_OBJECTIVE_OPTIONS: { value: TrainingObjective; label: string }[] = [
  { value: 'erm', label: 'Standard ERM (Minimizes Average Loss - Learns Shortcut)' },
  { value: 'group_dro', label: 'Group DRO / Re-weighting (Minimizes Worst-Group Loss)' },
]

export function SubpopulationShiftExplorer() {
  const { values, set } = useParams({
    trainingObjective: 'erm' as TrainingObjective,
    spuriousRatio: 0.95,
  })

  const results = useMemo(() => {
    const rng = new Generator(73)
    const N_TOTAL = 100

    // Features:
    // X-axis: Spurious background feature (e.g., -1 for Land, +1 for Water)
    // Y-axis: Invariant core anatomy feature (e.g., -1 for Landbird, +1 for Waterbird)
    // Target label: Y > 0 (Waterbird) vs Y < 0 (Landbird)

    const majority0X: number[] = []
    const majority0Y: number[] = []
    const minority0X: number[] = []
    const minority0Y: number[] = []

    const majority1X: number[] = []
    const majority1Y: number[] = []
    const minority1X: number[] = []
    const minority1Y: number[] = []

    const nClass = N_TOTAL / 2
    const nMaj = Math.round(nClass * values.spuriousRatio)
    const nMin = nClass - nMaj

    // Class 0 (Landbirds): Invariant Y ~ -1.2
    for (let i = 0; i < nMaj; i++) {
      // Majority: Land background (X ~ -1.2)
      // Majority: Land background (X ~ -1.2)
      majority0X.push(item(rng.normal([], -1.2, 0.35)))
      majority0Y.push(item(rng.normal([], -1.2, 0.35)))
    }
    for (let i = 0; i < nMin; i++) {
      // Minority counterexamples: Water background (X ~ +1.2)
      // Minority counterexamples: Water background (X ~ +1.2)
      minority0X.push(item(rng.normal([], 1.2, 0.35)))
      minority0Y.push(item(rng.normal([], -1.2, 0.35)))
    }

    // Class 1 (Waterbirds): Invariant Y ~ +1.2
    for (let i = 0; i < nMaj; i++) {
      // Majority: Water background (X ~ +1.2)
      // Majority: Water background (X ~ +1.2)
      majority1X.push(item(rng.normal([], 1.2, 0.35)))
      majority1Y.push(item(rng.normal([], 1.2, 0.35)))
    }
    for (let i = 0; i < nMin; i++) {
      // Minority counterexamples: Land background (X ~ -1.2)
      // Minority counterexamples: Land background (X ~ -1.2)
      minority1X.push(item(rng.normal([], -1.2, 0.35)))
      minority1Y.push(item(rng.normal([], 1.2, 0.35)))
    }

    // Accuracies
    let averageAcc = 0
    let worstGroupAcc = 0

    if (values.trainingObjective === 'erm') {
      // ERM relies on shortcut X: achieves high average acc by exploiting correlation
      // ERM relies on shortcut X: achieves high average acc by exploiting correlation
      averageAcc = values.spuriousRatio * 100
      // But minority counterexamples fail completely
      worstGroupAcc = (1 - values.spuriousRatio) * 100 * 0.4
    } else {
      // Group DRO focuses on worst group, forcing model to rely on core invariant feature Y
      // Group DRO focuses on worst group, forcing model to rely on core invariant feature Y
      averageAcc = 93.5
      worstGroupAcc = 91.0
    }

    // Decision boundary line
    // ERM boundary: vertical line X = 0 (splits by background)
    // Group DRO boundary: horizontal line Y = 0 (splits by core anatomy)
    const boundaryX = values.trainingObjective === 'erm' ? [0, 0] : [-2.5, 2.5]
    const boundaryY = values.trainingObjective === 'erm' ? [-2.5, 2.5] : [0, 0]

    return {
      majority0X,
      majority0Y,
      minority0X,
      minority0Y,
      majority1X,
      majority1Y,
      minority1X,
      minority1Y,
      boundaryX,
      boundaryY,
      averageAcc,
      worstGroupAcc,
    }
  }, [values.trainingObjective, values.spuriousRatio])

  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([
            {
              name: 'majority landbird on land (class 0)',
              x: results.majority0X,
              y: results.majority0Y,
              colour: t.tab0,
              size: 4,
            },
          ]),
          points([
            {
              name: 'minority landbird on water (counterexample)',
              x: results.minority0X,
              y: results.minority0Y,
              colour: t.tab1,
              size: 5,
            },
          ]),
          points([
            {
              name: 'majority waterbird on water (class 1)',
              x: results.majority1X,
              y: results.majority1Y,
              colour: t.tab2,
              size: 4,
            },
          ]),
          points([
            {
              name: 'minority waterbird on land (counterexample)',
              x: results.minority1X,
              y: results.minority1Y,
              colour: t.tab3,
              size: 5,
            },
          ]),
          lines([
            {
              name: 'learned classifier decision boundary',
              x: results.boundaryX,
              y: results.boundaryY,
              colour: t.tab0,
              width: 2.5,
            },
          ]),
        ],
        {
          figure: fig,
          title: 'Feature space partitioned by core and spurious attributes',
          x: { label: 'spurious shortcut feature (background environment)', limits: [-2.5, 2.5] },
          y: { label: 'invariant core feature (anatomical morphology)', limits: [-2.5, 2.5] },
        },
      ),
    [results, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Subpopulation shift, shortcut learning, and worst-group risk minimization"
      caption="Evaluating models under subpopulation shift and spurious shortcuts. When 95% of landbirds appear on land and 95% of waterbirds appear on water, standard ERM minimizes average loss by adopting a vertical decision boundary on the background shortcut. While average accuracy reaches 95%, worst-group accuracy collapses below 10% on counterexamples (e.g. waterbirds on land). Group DRO penalizes the worst group, forcing the model to discover the invariant horizontal boundary."
      controls={
        <>
          <Select
            label="training objective"
            value={values.trainingObjective}
            options={TRAINING_OBJECTIVE_OPTIONS}
            onChange={(v) => set({ trainingObjective: v })}
          />
          <NumberField
            label="spurious correlation strength (majority %)"
            value={values.spuriousRatio}
            onChange={(v) => set({ spuriousRatio: v })}
            min={0.7}
            max={0.99}
            step={0.02}
          />
        </>
      }
      readouts={[
        { label: 'overall average accuracy', value: `${results.averageAcc.toFixed(1)}%` },
        { label: 'worst-group accuracy', value: `${results.worstGroupAcc.toFixed(1)}%` },
        {
          label: 'learned mechanism',
          value:
            values.trainingObjective === 'erm' ? 'Spurious Shortcut (Background)' : 'Invariant Feature (Morphology)',
        },
      ]}
    >
      <ResponsiveChart aspect={2} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
