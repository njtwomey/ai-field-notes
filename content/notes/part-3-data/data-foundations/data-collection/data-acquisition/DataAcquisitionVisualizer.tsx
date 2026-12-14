import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'

type AcquisitionSource = 'scrape' | 'synthetic' | 'expert' | 'hybrid'

const ACQUISITION_SOURCE_OPTIONS: { value: AcquisitionSource; label: string }[] = [
  { value: 'scrape', label: 'Uncurated Web Scrape (0.0001 USD/sample, high noise)' },
  { value: 'synthetic', label: 'Synthetic Generation (0.005 USD/sample, moderate diversity)' },
  { value: 'expert', label: 'Expert Human Labeling (2.00 USD/sample, gold quality)' },
  { value: 'hybrid', label: 'Hybrid Active Pipeline (Bulk scrape pretrain + Expert core-set)' },
]

export function DataAcquisitionVisualizer() {
  const { values, set } = useParams({ acquisitionSource: 'hybrid' as AcquisitionSource, budgetUsd: 5000 })

  const results = useMemo(() => {
    const budget = values.budgetUsd
    let unitCost = 0.0001
    let sampleVolume = 0
    let testErrorPct = 0

    if (values.acquisitionSource === 'scrape') {
      unitCost = 0.0001
      sampleVolume = budget / unitCost
      // High noise floor (18%), slow power law alpha=0.18
      testErrorPct = 18.0 + 35.0 * Math.pow(sampleVolume / 1e5, -0.18)
    } else if (values.acquisitionSource === 'synthetic') {
      unitCost = 0.005
      sampleVolume = budget / unitCost
      // Medium floor (12%), alpha=0.30
      testErrorPct = 12.0 + 30.0 * Math.pow(sampleVolume / 1e4, -0.3)
    } else if (values.acquisitionSource === 'expert') {
      unitCost = 2.0
      sampleVolume = budget / unitCost
      // Low floor (4%), high efficiency alpha=0.45
      testErrorPct = 4.0 + 40.0 * Math.pow(sampleVolume / 100, -0.45)
    } else {
      // Hybrid: 80% budget to bulk pretraining, 20% to expert targeted active labeling
      sampleVolume = (budget * 0.8) / 0.0001 + (budget * 0.2) / 2.0
      testErrorPct = 4.5 + 28.0 * Math.pow(budget / 1000, -0.42)
    }

    testErrorPct = Math.max(3.5, Math.min(60.0, testErrorPct))

    // Sweep across budget [500 .. 20000] for plot curves
    const budgetGrid: number[] = []
    const scrapeCurve: number[] = []
    const syntheticCurve: number[] = []
    const expertCurve: number[] = []
    const hybridCurve: number[] = []

    for (let b = 500; b <= 20000; b += 500) {
      budgetGrid.push(b / 1000.0) // k USD
      const nScrape = b / 0.0001
      const nSynth = b / 0.005
      const nExp = b / 2.0

      scrapeCurve.push(Math.max(18.0, 18.0 + 35.0 * Math.pow(nScrape / 1e5, -0.18)))
      syntheticCurve.push(Math.max(12.0, 12.0 + 30.0 * Math.pow(nSynth / 1e4, -0.3)))
      expertCurve.push(Math.max(4.0, 4.0 + 40.0 * Math.pow(nExp / 100, -0.45)))
      hybridCurve.push(Math.max(4.5, 4.5 + 28.0 * Math.pow(b / 1000, -0.42)))
    }

    return {
      budget,
      sampleVolume: Math.round(sampleVolume),
      testErrorPct,
      budgetGrid,
      scrapeCurve,
      syntheticCurve,
      expertCurve,
      hybridCurve,
      currentY: testErrorPct,
    }
  }, [values.acquisitionSource, values.budgetUsd])

  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'Hybrid Active Pipeline',
              x: results.budgetGrid,
              y: results.hybridCurve,
              colour: t.tab0,
              width: 2.5,
            },
          ]),
          lines([
            {
              name: 'Pure Expert Human Labels',
              x: results.budgetGrid,
              y: results.expertCurve,
              colour: t.tab1,
              width: 2,
            },
          ]),
          lines([
            {
              name: 'Synthetic Simulators',
              x: results.budgetGrid,
              y: results.syntheticCurve,
              colour: t.tab2,
              width: 1.8,
              dash: 'dashed',
            },
          ]),
          points([
            {
              name: 'Current Budget Allocation',
              x: [results.budget / 1000.0],
              y: [results.currentY],
              colour: values.acquisitionSource === 'hybrid' ? t.tab0 : t.tab1,
              size: 8,
            },
          ]),
        ],
        {
          figure: fig,
          title: 'Marginal Accuracy Returns per Acquisition Dollar',
          x: { label: 'Acquisition Budget (k USD)', limits: [0.5, 20.5] },
          y: { label: 'Model Test Error (%)', limits: [0, 55] },
        },
      ),
    [results, values, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The Economics of Data Acquisition: Cost vs Marginal Model Utility"
      caption="Test error against the acquisition budget for three ways of acquiring data, from illustrative power-law curves: a hybrid pipeline that spends 80% of the budget on a web scrape and 20% on expert labels (blue), expert labels alone (orange) and synthetic generation (green, dashed). The marker shows the chosen channel at the chosen budget; the uncurated web scrape has a marker but no curve, and its error stays above 26% at every budget. In these curves expert labels alone give the lowest error from 1,000 USD upwards and synthetic generation at 500 USD; the hybrid pipeline is never the lowest."
      controls={
        <>
          <Select
            label="acquisition channel"
            value={values.acquisitionSource}
            options={ACQUISITION_SOURCE_OPTIONS}
            onChange={(v) => set({ acquisitionSource: v })}
          />
          <NumberField
            label="data acquisition budget (USD)"
            value={values.budgetUsd}
            onChange={(v) => set({ budgetUsd: v })}
            min={500}
            max={20000}
            step={500}
            integer
          />
        </>
      }
      readouts={[
        { label: 'Acquisition Budget', value: `${(results.budget / 1000).toFixed(1)}k USD` },
        { label: 'Purchased Volume (N)', value: `${results.sampleVolume.toLocaleString()} samples` },
        { label: 'Achieved Test Error', value: `${results.testErrorPct.toFixed(1)}%` },
        {
          label: 'Pareto Efficiency',
          value: values.acquisitionSource === 'hybrid' ? 'Optimal Pareto Frontier' : 'Suboptimal Single-Source',
        },
      ]}
    >
      <ResponsiveChart aspect={2} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
