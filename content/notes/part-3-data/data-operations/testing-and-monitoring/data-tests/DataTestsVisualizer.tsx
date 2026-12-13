import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'

type AssertionType = 'split_overlap' | 'join_invariant' | 'golden_regression'

const ASSERTION_TYPE_OPTIONS: { value: AssertionType; label: string }[] = [
  { value: 'split_overlap', label: 'Split-Overlap Invariant (Assert Train ∩ Test == ∅: Breck et al. 2017)' },
  { value: 'join_invariant', label: 'Join Multiplicity Invariant (Assert RowCount(Out) == RowCount(Base))' },
  { value: 'golden_regression', label: 'Golden Sample Regression (Assert |f(x) - f_golden(x)| < 1e-6)' },
]

export function DataTestsVisualizer() {
  const { values, set } = useParams({ assertionType: 'split_overlap' as AssertionType, corruptionLevel: 2 })
  const { assertionType, corruptionLevel } = values

  const results = useMemo(() => {
    // Generate detection probability curves across defect injection p in [0, 10]%
    const pGrid: number[] = []
    const detectionProbGrid: number[] = []

    for (let p = 0; p <= 10; p += 1) {
      pGrid.push(p)
      let prob = 0
      if (p === 0) {
        prob = 0.0 // Zero defects, test passes cleanly
      } else {
        // Statistical detection power scales sharply with sample size N
        prob = Math.min(100, 100.0 * (1.0 - Math.pow(1.0 - p / 100, 150)))
      }
      detectionProbGrid.push(prob)
    }

    const currentP = corruptionLevel
    let currentDetectionProb = 0
    if (currentP === 0) {
      currentDetectionProb = 0.0
    } else {
      currentDetectionProb = Math.min(100, 100.0 * (1.0 - Math.pow(1.0 - currentP / 100, 150)))
    }

    let ciStatus = ''
    let assertionMessage = ''

    if (currentP === 0) {
      ciStatus = 'CI Green (All assertions passed)'
      assertionMessage = 'Zero violations detected'
    } else {
      ciStatus = 'CI Blocked (Pipeline aborted prior to training)'
      if (assertionType === 'split_overlap') {
        assertionMessage = `Leakage caught: ${currentP}% contamination between train and test splits`
      } else if (assertionType === 'join_invariant') {
        assertionMessage = `Join explosion caught: row count increased by ${currentP * 1.5}%`
      } else {
        assertionMessage = `Regression detected: ${currentP} golden sample feature values drifted`
      }
    }

    return {
      pGrid,
      detectionProbGrid,
      currentP,
      currentDetectionProb,
      ciStatus,
      assertionMessage,
    }
  }, [assertionType, corruptionLevel])

  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'defect catch probability (%)',
              x: results.pGrid,
              y: results.detectionProbGrid,
              colour: results.currentP > 0 ? t.tab1 : t.tab0,
              width: 2.5,
            },
          ]),
          points([
            {
              name: 'current defect rate',
              x: [results.currentP],
              y: [results.currentDetectionProb],
              colour: results.currentP > 0 ? t.tab1 : t.tab0,
              size: 6,
            },
          ]),
        ],
        {
          figure: fig,
          title: 'Defect interception rate vs defect injection rate',
          x: { label: 'injected pipeline defect rate (%)', limits: [0, 10] },
          y: { label: 'pipeline test detection & catch rate (%)', limits: [0, 105] },
        },
      ),
    [results, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Automated data pipeline unit testing and CI assertion dynamics"
      caption="Evaluating unit test assertions for data engineering pipelines (Breck et al. 2017). Split-overlap assertions verify that training and test partitions share zero overlapping entity identifiers, preventing data leakage before model training commences. Join multiplicity tests verify that dimensional joins do not silently duplicate rows via 1-to-many Cartesian expansion. Golden sample assertions verify numerical determinism across software dependency updates."
      controls={
        <>
          <Select
            label="data pipeline unit test"
            value={assertionType}
            options={ASSERTION_TYPE_OPTIONS}
            onChange={(v) => set({ assertionType: v })}
          />
          <NumberField
            label="synthetic pipeline defect injection rate (%)"
            value={corruptionLevel}
            onChange={(v) => set({ corruptionLevel: v })}
            min={0}
            max={10}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'CI pipeline status', value: results.ciStatus },
        { label: 'test assertion result', value: results.assertionMessage },
        { label: 'defect interception power', value: `${results.currentDetectionProb.toFixed(1)}% caught in CI` },
      ]}
    >
      <ResponsiveChart aspect={2} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
