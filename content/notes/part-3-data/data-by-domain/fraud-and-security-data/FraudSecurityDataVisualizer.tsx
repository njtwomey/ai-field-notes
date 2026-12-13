import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'

type AnalysisType = 'base_rate' | 'delayed_chargeback'

const ANALYSIS_TYPE_OPTIONS: { value: AnalysisType; label: string }[] = [
  {
    value: 'base_rate',
    label: 'Base-Rate Fallacy (Extreme class rarity vs investigator precision: Sommer & Paxson 2010)',
  },
  { value: 'delayed_chargeback', label: 'Chargeback Latency (Delayed ground-truth labels: Dal Pozzolo et al. 2015)' },
]

export function FraudSecurityDataVisualizer() {
  const tokens = useTokens()
  const { values, set } = useParams({ analysisType: 'base_rate' as AnalysisType, sliderParam: 5 })

  const results = useMemo(() => {
    // Generate trade-off curves across parameter in [1, 30]
    const xGrid: number[] = []
    const yGrid: number[] = []

    for (let x = 1; x <= 30; x += 1) {
      xGrid.push(x)
      let val = 0
      if (values.analysisType === 'base_rate') {
        // True positive rate TPR = 0.90, base rate p = 0.001 (1 in 1000)
        // False positive rate fpr = x * 0.001
        const p = 0.001
        const tpr = 0.9
        const fpr = x * 0.001
        // Precision = (tpr * p) / (tpr * p + fpr * (1 - p)) * 100%
        val = ((tpr * p) / (tpr * p + fpr * (1.0 - p))) * 100.0
      } else {
        // Cumulative chargeback arrival percentage: 1 - exp(-0.08 * x)
        val = 100.0 * (1.0 - Math.exp(-0.08 * x * 2.5))
      }
      yGrid.push(val)
    }

    const currentX = values.sliderParam
    let readoutLabelA = ''
    let readoutValA = ''
    let readoutLabelB = ''
    let readoutValB = ''
    let operationalState = ''

    if (values.analysisType === 'base_rate') {
      const p = 0.001
      const tpr = 0.9
      const fpr = currentX * 0.001
      const precision = ((tpr * p) / (tpr * p + fpr * (1.0 - p))) * 100.0
      readoutLabelA = 'effective investigator precision'
      readoutValA = `${precision.toFixed(1)}% (${(100 - precision).toFixed(1)}% false alarms)`
      readoutLabelB = 'classifier false positive rate'
      readoutValB = `${(fpr * 100).toFixed(2)}%`
      operationalState =
        precision < 20.0 ? 'Investigator Fatigue (Overwhelming false alarm queue)' : 'Viable Triaging Queue'
    } else {
      const completion = 100.0 * (1.0 - Math.exp(-0.08 * currentX * 2.5))
      readoutLabelA = 'chargeback labels confirmed'
      readoutValA = `${completion.toFixed(1)}%`
      readoutLabelB = 'observation latency window'
      readoutValB = `${currentX * 2.5} days elapsed`
      operationalState =
        completion < 80.0 ? 'Label Lag: Recent transaction records suffer high false negative rate' : 'Matured Cohort'
    }

    return {
      xGrid,
      yGrid,
      currentX,
      currentY: yGrid[currentX - 1],
      readoutLabelA,
      readoutValA,
      readoutLabelB,
      readoutValB,
      operationalState,
    }
  }, [values.analysisType, values.sliderParam])

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'security metric curve',
              x: results.xGrid,
              y: results.yGrid,
              colour: values.analysisType === 'base_rate' ? tokens.tab1 : tokens.tab0,
              width: 2.5,
            },
          ]),
          points([
            {
              name: 'current operational operating point',
              x: [results.currentX],
              y: [results.currentY],
              colour: values.analysisType === 'base_rate' ? tokens.tab1 : tokens.tab0,
              size: 6,
            },
          ]),
        ],
        {
          figure: fig,
          title:
            values.analysisType === 'base_rate'
              ? 'Investigator precision vs false positive rate'
              : 'Cumulative fraud label arrival vs elapsed days',
          x: {
            label:
              values.analysisType === 'base_rate'
                ? 'classifier false positive rate (x 0.1%)'
                : 'elapsed chargeback observation horizon (days)',
            limits: [1, 30],
          },
          y: {
            label:
              values.analysisType === 'base_rate'
                ? 'investigator precision / PPV (%)'
                : 'confirmed fraud labels received (%)',
            limits: [0, 100],
          },
        },
      ),
    [results, values, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Fraud and security data: base-rate fallacy and delayed chargeback feedback"
      caption="Evaluating data dynamics in fraud and intrusion detection (Sommer & Paxson 2010, Dal Pozzolo et al. 2015). Because genuine fraud is extremely rare (e.g. 1 in 1,000 transactions), the base-rate fallacy dictates that even a highly specific classifier (FPR = 0.5%) produces an alert queue where over 80% of flagged events are false positives. Furthermore, confirmed fraud labels take 30 to 90 days to materialize via banking chargebacks, forcing models to train on severely delayed feedback."
      controls={
        <>
          <Select
            width="fill"
            label="fraud data challenge"
            value={values.analysisType}
            onChange={(v) => set({ analysisType: v })}
            options={ANALYSIS_TYPE_OPTIONS}
          />
          <NumberField
            label="false positive rate (0.1% increments) / observation horizon (days)"
            value={values.sliderParam}
            onChange={(v) => set({ sliderParam: v })}
            min={1}
            max={30}
            step={1}
          />
        </>
      }
      readouts={[
        { label: results.readoutLabelA, value: results.readoutValA },
        { label: results.readoutLabelB, value: results.readoutValB },
        { label: 'operational impact', value: results.operationalState },
      ]}
    >
      <ResponsiveChart aspect={2} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
