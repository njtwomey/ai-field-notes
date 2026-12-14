import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item } from 'omai-engine/tensor'

type TrainingObjective = 'erm' | 'group_dro'

const TRAINING_OBJECTIVE_OPTIONS: { value: TrainingObjective; label: string }[] = [
  { value: 'erm', label: 'Standard ERM (Minimizes Average Loss - Learns Shortcut)' },
  { value: 'group_dro', label: 'Group DRO / Re-weighting (Minimizes Worst-Group Loss)' },
]

export function SubpopulationShiftExplorer() {
  const { values, set } = useParams({
    trainingObjective: 'erm' as TrainingObjective,
    spuriousRatio: 0.96,
  })

  const results = useMemo(() => {
    const rng = new Generator(keyFromPath(73))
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
      majority0X.push(item(rng.normal([], -1.2, 0.35)))
      majority0Y.push(item(rng.normal([], -1.2, 0.35)))
    }
    for (let i = 0; i < nMin; i++) {
      // Minority counterexamples: Water background (X ~ +1.2)
      minority0X.push(item(rng.normal([], 1.2, 0.35)))
      minority0Y.push(item(rng.normal([], -1.2, 0.35)))
    }

    // Class 1 (Waterbirds): Invariant Y ~ +1.2
    for (let i = 0; i < nMaj; i++) {
      // Majority: Water background (X ~ +1.2)
      majority1X.push(item(rng.normal([], 1.2, 0.35)))
      majority1Y.push(item(rng.normal([], 1.2, 0.35)))
    }
    for (let i = 0; i < nMin; i++) {
      // Minority counterexamples: Land background (X ~ -1.2)
      minority1X.push(item(rng.normal([], -1.2, 0.35)))
      minority1Y.push(item(rng.normal([], 1.2, 0.35)))
    }

    // Decision boundary: ERM splits on the background (x = 0), group DRO on the core feature (y = 0)
    const erm = values.trainingObjective === 'erm'
    const boundaryX = erm ? [0, 0] : [-2.5, 2.5]
    const boundaryY = erm ? [-2.5, 2.5] : [0, 0]

    // Accuracy of that boundary on each of the four drawn groups (class 1 predicted on the positive side)
    const accuracy = (xs: number[], ys: number[], label: 0 | 1) =>
      xs.filter((x, i) => ((erm ? x : ys[i]) > 0 ? 1 : 0) === label).length / Math.max(1, xs.length)
    const groups = [
      { n: majority0X.length, acc: accuracy(majority0X, majority0Y, 0) },
      { n: minority0X.length, acc: accuracy(minority0X, minority0Y, 0) },
      { n: majority1X.length, acc: accuracy(majority1X, majority1Y, 1) },
      { n: minority1X.length, acc: accuracy(minority1X, minority1Y, 1) },
    ].filter((g) => g.n > 0)
    const averageAcc = (100 * groups.reduce((a, g) => a + g.n * g.acc, 0)) / groups.reduce((a, g) => a + g.n, 0)
    const worstGroupAcc = 100 * Math.min(...groups.map((g) => g.acc))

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
              name: 'landbird on land (majority)',
              x: results.majority0X,
              y: results.majority0Y,
              colour: t.tab0,
              size: 5,
            },
            {
              name: 'waterbird on water (majority)',
              x: results.majority1X,
              y: results.majority1Y,
              colour: t.tab1,
              size: 5,
            },
            ...(results.minority0X.length > 0
              ? [
                  {
                    name: 'landbird on water (minority)',
                    x: results.minority0X,
                    y: results.minority0Y,
                    colour: t.tab0,
                    size: 8,
                    symbol: 'triangle',
                  },
                  {
                    name: 'waterbird on land (minority)',
                    x: results.minority1X,
                    y: results.minority1Y,
                    colour: t.tab1,
                    size: 8,
                    symbol: 'triangle',
                  },
                ]
              : []),
          ]),
          lines([
            {
              name: 'learned decision boundary',
              x: results.boundaryX,
              y: results.boundaryY,
              colour: t.fg,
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
      caption="One hundred birds, 50 of each class (landbirds blue, waterbirds orange), against a spurious background feature (horizontal) and an invariant core feature (vertical); circles are the majority groups, whose background matches their class, and triangles the minority counterexamples. The field sets the share of each class in its majority group. Standard ERM minimises the average loss and here splits on the background (ink vertical line): its average accuracy equals the majority share, 96% at the default 0.96, while every counterexample is misclassified, so its worst-group accuracy is 0%. Group DRO minimises the worst group's loss, which forces the split onto the core feature (ink horizontal line) and classifies every group correctly. The readouts are computed from the drawn points."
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
            max={0.98}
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
