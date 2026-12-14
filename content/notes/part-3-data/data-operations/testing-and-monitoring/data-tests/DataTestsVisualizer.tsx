import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'

/** Rows the data test checks. */
const ROWS_CHECKED = 150

export function DataTestsVisualizer() {
  const { values, set } = useParams({ corruptionLevel: 2 })
  const { corruptionLevel } = values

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
        prob = Math.min(100, 100.0 * (1.0 - Math.pow(1.0 - p / 100, ROWS_CHECKED)))
      }
      detectionProbGrid.push(prob)
    }

    const currentP = corruptionLevel
    let currentDetectionProb = 0
    if (currentP === 0) {
      currentDetectionProb = 0.0
    } else {
      currentDetectionProb = Math.min(100, 100.0 * (1.0 - Math.pow(1.0 - currentP / 100, ROWS_CHECKED)))
    }

    const ciStatus =
      currentP === 0
        ? 'CI green (no defects to catch)'
        : `CI blocked in ${currentDetectionProb.toFixed(1)}% of runs, green in ${(100 - currentDetectionProb).toFixed(1)}%`
    const assertionMessage = `${((ROWS_CHECKED * currentP) / 100).toFixed(1)} defective rows expected among the ${ROWS_CHECKED} checked`

    return {
      pGrid,
      detectionProbGrid,
      currentP,
      currentDetectionProb,
      ciStatus,
      assertionMessage,
    }
  }, [corruptionLevel])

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
              colour: t.tab0,
              width: 2.5,
            },
          ]),
          points([
            {
              name: 'current defect rate',
              x: [results.currentP],
              y: [results.currentDetectionProb],
              colour: t.fg,
              symbol: 'diamond',
              size: 10,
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
      caption="The probability that a data test checking 150 rows catches a defect, $1 - (1 - p)^{150}$, against the share $p$ of defective rows, from 0% to 10%; the ink diamond shows the chosen defect rate. One defective row in a hundred is caught with probability 78%, and 3% or more with probability 99%. The curve is the same for any row-level assertion, such as split overlap, join multiplicity or a golden sample."
      controls={
        <>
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
        { label: 'defective rows checked', value: results.assertionMessage },
        { label: 'defect interception power', value: `${results.currentDetectionProb.toFixed(1)}% caught in CI` },
      ]}
    >
      <ResponsiveChart aspect={2} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
