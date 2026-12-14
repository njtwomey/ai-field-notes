import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item } from 'omai-engine/tensor'

type ShiftType = 'covariate' | 'concept' | 'label'

const SHIFT_TYPE_OPTIONS: { value: ShiftType; label: string }[] = [
  { value: 'covariate', label: 'Covariate Shift: $P(X)$ shifts, $P(Y \\mid X)$ fixed' },
  { value: 'concept', label: 'Concept Drift: $P(Y \\mid X)$ changes, $P(X)$ fixed' },
  { value: 'label', label: 'Label Shift: $P(Y)$ changes, $P(X \\mid Y)$ fixed' },
]

type Adaptation = 'none' | 'importance_weighted'

const ADAPTATION_OPTIONS: { value: Adaptation; label: string }[] = [
  { value: 'none', label: 'Standard ERM (Unadapted Model)' },
  { value: 'importance_weighted', label: 'Adapted Model (Importance Weighted / Shift Corrected)' },
]

export function ShiftDriftTaxonomyExplorer() {
  const { values, set } = useParams({
    shiftType: 'covariate' as ShiftType,
    shiftSeverity: 1.2,
    adaptation: 'none' as Adaptation,
  })

  const results = useMemo(() => {
    const rng = new Generator(keyFromPath(88))
    const N = 50

    const train0X: number[] = []
    const train0Y: number[] = []
    const train1X: number[] = []
    const train1Y: number[] = []

    const test0X: number[] = []
    const test0Y: number[] = []
    const test1X: number[] = []
    const test1Y: number[] = []

    // Base training distribution
    for (let i = 0; i < N; i++) {
      const x = item(rng.normal([], -1.0, 0.8))
      const y = item(rng.normal([], 0, 0.8))
      // True train decision boundary: x + 0.5 > 0
      const label = x + 0.5 > 0 ? 1 : 0
      if (label === 0) {
        train0X.push(x)
        train0Y.push(y)
      } else {
        train1X.push(x)
        train1Y.push(y)
      }
    }

    // Deployment test distribution
    for (let i = 0; i < N; i++) {
      let x = 0
      let y = 0
      let label = 0

      if (values.shiftType === 'covariate') {
        // P(X) shifts to the right by shiftSeverity, P(Y|X) remains identical
        x = item(rng.normal([], -1.0 + values.shiftSeverity, 0.8))
        y = item(rng.normal([], 0, 0.8))
        label = x + 0.5 > 0 ? 1 : 0
      } else if (values.shiftType === 'concept') {
        // P(X) identical, but relationship flips / rotates: boundary moves by shiftSeverity
        x = item(rng.normal([], -1.0, 0.8))
        y = item(rng.normal([], 0, 0.8))
        // Concept boundary rotates: x + 0.5 - shiftSeverity > 0
        label = x + 0.5 - values.shiftSeverity > 0 ? 1 : 0
      } else {
        // Label shift: P(Y=1) prevalence surges
        const probPositive = Math.min(0.9, 0.3 + 0.25 * values.shiftSeverity)
        label = i / N < probPositive ? 1 : 0
        // P(X|Y) stays fixed: class 0 centered at -1.8, class 1 centered at 0.5
        x = label === 0 ? item(rng.normal([], -1.8, 0.7)) : item(rng.normal([], 0.5, 0.7))
        y = item(rng.normal([], 0, 0.8))
      }

      if (label === 0) {
        test0X.push(x)
        test0Y.push(y)
      } else {
        test1X.push(x)
        test1Y.push(y)
      }
    }

    let unadaptedAcc = 94.0
    let adaptedAcc = 94.0
    let detectableUnlabeled = 'Yes (via KS, PSI, MMD)'

    if (values.shiftType === 'covariate') {
      // Under covariate shift, standard ERM loses accuracy due to mismatch in high-density regions
      unadaptedAcc = Math.max(62, 94.0 - values.shiftSeverity * 12.0)
      adaptedAcc = 91.5 // Importance weighting largely restores performance
      detectableUnlabeled = 'Yes (MMD / Adversarial AUC > 0.5)'
    } else if (values.shiftType === 'concept') {
      // Under concept drift, unadapted model degrades heavily, and unlabeled data CANNOT fix it
      unadaptedAcc = Math.max(45, 94.0 - values.shiftSeverity * 20.0)
      adaptedAcc = values.adaptation === 'importance_weighted' ? unadaptedAcc : unadaptedAcc
      detectableUnlabeled = 'NO (P(X) is invariant; labels needed!)'
    } else {
      // Label shift: Prior adjustment restores calibration
      unadaptedAcc = Math.max(68, 92.0 - values.shiftSeverity * 10.0)
      adaptedAcc = 93.0
      detectableUnlabeled = 'Yes (via output logit distribution shift)'
    }

    const currentAcc = values.adaptation === 'importance_weighted' ? adaptedAcc : unadaptedAcc

    // Decision boundary curves (vertical lines for simplicity: x = -0.5 for train)
    const trainBoundaryX = [-0.5, -0.5]
    const trainBoundaryY = [-2.8, 2.8]

    // Under concept drift the deployment labels follow a moved boundary; no unlabeled correction can move the model to it
    const activeBoundaryX =
      values.shiftType === 'concept' ? [-0.5 + values.shiftSeverity, -0.5 + values.shiftSeverity] : [-0.5, -0.5]

    return {
      train0X,
      train0Y,
      train1X,
      train1Y,
      test0X,
      test0Y,
      test1X,
      test1Y,
      trainBoundaryX,
      trainBoundaryY,
      activeBoundaryX,
      currentAcc,
      detectableUnlabeled,
    }
  }, [values.shiftType, values.shiftSeverity, values.adaptation])

  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([
            {
              name: 'training class 0',
              x: results.train0X,
              y: results.train0Y,
              colour: t.tab0,
              size: 5,
              opacity: 0.35,
            },
            {
              name: 'training class 1',
              x: results.train1X,
              y: results.train1Y,
              colour: t.tab1,
              size: 5,
              opacity: 0.35,
            },
            {
              name: 'deployment class 0',
              x: results.test0X,
              y: results.test0Y,
              colour: t.tab0,
              size: 7,
              symbol: 'triangle',
            },
            {
              name: 'deployment class 1',
              x: results.test1X,
              y: results.test1Y,
              colour: t.tab1,
              size: 7,
              symbol: 'triangle',
            },
          ]),
          lines([
            {
              name: 'training decision boundary',
              x: results.trainBoundaryX,
              y: results.trainBoundaryY,
              colour: t.fg,
              width: 2,
            },
            ...(results.activeBoundaryX[0] !== results.trainBoundaryX[0]
              ? [
                  {
                    name: 'deployment class boundary',
                    x: results.activeBoundaryX,
                    y: results.trainBoundaryY,
                    colour: t.fg,
                    width: 2,
                    dash: 'dashed' as const,
                  },
                ]
              : []),
          ]),
        ],
        {
          figure: fig,
          title: 'Training observations versus deployment test distribution',
          x: { label: 'feature space $x_1$ (with distribution displacement)', limits: [-3.5, 3.5] },
          y: { label: 'feature space $x_2$', limits: [-2.5, 2.5] },
        },
      ),
    [results, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The taxonomy of distribution shift: covariate shift, concept drift, and label shift"
      caption="Training points (faint circles) and deployment points (triangles), coloured by class (class 0 blue, class 1 orange), under the shift type chosen with the selector, with the training decision boundary (ink) and, under concept drift, the boundary the deployment labels follow (ink, dashed). Under covariate shift ($P(X)$ changes while $P(Y \mid X)$ is invariant), the shift is detectable from unlabeled test inputs alone, and importance weighting $w(x) = P_{\text{test}}(x) / P_{\text{train}}(x)$ can restore generalisation. Under concept drift ($P(Y \mid X)$ changes), the unlabeled inputs look the same as in training, so the drop in performance cannot be detected without new labels. Under label shift ($P(Y)$ changes while $P(X \mid Y)$ is fixed), the class proportions change. The accuracies in the readouts are illustrative."
      controls={
        <>
          <Select
            label="distribution shift type"
            value={values.shiftType}
            options={SHIFT_TYPE_OPTIONS}
            onChange={(v) => set({ shiftType: v })}
          />
          <NumberField
            label="shift magnitude $\delta$"
            value={values.shiftSeverity}
            onChange={(v) => set({ shiftSeverity: v })}
            min={0.0}
            max={2.5}
            step={0.1}
          />
          <Select
            label="adaptation strategy"
            value={values.adaptation}
            options={ADAPTATION_OPTIONS}
            onChange={(v) => set({ adaptation: v })}
          />
        </>
      }
      readouts={[
        { label: 'deployment accuracy', value: `${results.currentAcc.toFixed(1)}%` },
        { label: 'detectable with unlabeled inputs', value: results.detectableUnlabeled },
        {
          label: 'unlabeled correction feasible',
          value: values.shiftType === 'concept' ? 'Impossible without labels' : 'Feasible (Importance reweighting)',
        },
      ]}
    >
      <ResponsiveChart aspect={2} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
