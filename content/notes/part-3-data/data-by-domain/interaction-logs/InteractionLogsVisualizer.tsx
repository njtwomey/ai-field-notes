import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'

type ViewMode = 'examination_curve' | 'observed_ctr'

const VIEW_MODE_OPTIONS: { value: ViewMode; label: string }[] = [
  { value: 'examination_curve', label: 'Examination Propensity $P(E=1 \\mid \\mathrm{rank}\\ k)$' },
  { value: 'observed_ctr', label: 'Observed CTR $P(C=1)$ vs True Relevance' },
]

export function InteractionLogsVisualizer() {
  const tokens = useTokens()
  const { values, set } = useParams({ viewMode: 'observed_ctr' as ViewMode, positionDecay: 0.8 })

  const results = useMemo(() => {
    // 5 items in fixed display rank 1..5 with true intrinsic relevance
    const ranks = [1, 2, 3, 4, 5]
    const trueRelevance = [0.25, 0.4, 0.85, 0.3, 0.7] // Item 3 is most relevant (0.85), followed by Item 5 (0.70)

    const eta = values.positionDecay

    const propensities = ranks.map((k) => 1.0 / Math.pow(k, eta))
    const observedCTR = ranks.map((_, idx) => propensities[idx] * trueRelevance[idx])
    const ipsRelevance = observedCTR.map((ctr, idx) => ctr / propensities[idx])

    // For plot:
    // If examination_curve, plot p(k) vs k
    // If observed_ctr, plot observed CTR vs rank k
    const xPositions: number[] = []
    const yValues: number[] = []

    if (values.viewMode === 'examination_curve') {
      for (let k = 1; k <= 5; k += 0.2) {
        xPositions.push(k)
        yValues.push(1.0 / Math.pow(k, eta))
      }
    } else {
      ranks.forEach((k, idx) => {
        xPositions.push(k)
        yValues.push(observedCTR[idx])
      })
    }

    // Identify which rank got the most clicks
    let maxCtr = -1
    let mostClickedRank = 1
    observedCTR.forEach((ctr, idx) => {
      if (ctr > maxCtr) {
        maxCtr = ctr
        mostClickedRank = idx + 1
      }
    })

    const rank1CTR = observedCTR[0]
    const bestItemRank = 3 // index 2, true relevance 0.85
    const bestItemCTR = observedCTR[2]

    const rankingInversion = mostClickedRank !== bestItemRank

    return {
      xPositions,
      yValues,
      ranks,
      observedCTR,
      trueRelevance,
      propensities,
      ipsRelevance,
      rank1CTR,
      bestItemCTR,
      mostClickedRank,
      rankingInversion,
    }
  }, [values.positionDecay, values.viewMode])

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          ...(values.viewMode === 'examination_curve'
            ? [
                lines([
                  {
                    name: 'Examination $P(E=1 \\mid k)$',
                    x: results.xPositions,
                    y: results.yValues,
                    colour: tokens.tab0,
                    width: 2.5,
                  },
                ]),
              ]
            : [
                points([
                  {
                    name: 'Observed CTR $P(C=1)$',
                    x: results.ranks,
                    y: results.observedCTR,
                    colour: tokens.tab1,
                    size: 8,
                  },
                  {
                    name: 'True Intrinsic Relevance',
                    x: results.ranks,
                    y: results.trueRelevance,
                    colour: tokens.tab0,
                    size: 6,
                  },
                ]),
              ]),
        ],
        {
          figure: fig,
          title: 'Examination Decay & Click Attenuation',
          x: {
            label: 'Display Position / Rank ($k$)',
            limits: [0.8, 5.2],
          },
          y: {
            label: values.viewMode === 'examination_curve' ? 'Examination Propensity' : 'Observed Click Rate',
            limits: [0, 1.05],
          },
        },
      ),
    [results, values, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Position Bias and Inverse Propensity Weighting in Interaction Telemetry"
      caption="Item 3 is the most relevant ($r = 0.85$), but sits at rank 3. As position bias increases, rank 1 receives disproportionate clicks despite mediocre true quality ($r = 0.25$). Inverse propensity scoring (IPS) weights each click by $1/P(\text{examined} \mid \text{rank})$ to recover true item quality."
      controls={
        <>
          <Select
            width="auto"
            label="feedback view"
            value={values.viewMode}
            onChange={(v) => set({ viewMode: v })}
            options={VIEW_MODE_OPTIONS}
          />
          <NumberField
            label="position bias exponent ($\eta$: $P(E) = 1 / k^\eta$)"
            value={values.positionDecay}
            onChange={(v) => set({ positionDecay: v })}
            min={0}
            max={1.5}
            step={0.1}
          />
        </>
      }
      readouts={[
        {
          label: 'Most Clicked Item',
          value: `Rank ${results.mostClickedRank} (${results.rankingInversion ? 'Biased Inversion!' : 'True Best Item'})`,
        },
        { label: 'Rank 1 CTR (True $r = 0.25$)', value: `${(results.rank1CTR * 100).toFixed(1)}%` },
        { label: 'Rank 3 CTR (True $r = 0.85$)', value: `${(results.bestItemCTR * 100).toFixed(1)}%` },
        {
          label: 'IPS Debiasing',
          value: results.rankingInversion ? 'IPS restores correct rank order' : 'True order preserved',
        },
      ]}
    >
      <ResponsiveChart aspect={2} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
