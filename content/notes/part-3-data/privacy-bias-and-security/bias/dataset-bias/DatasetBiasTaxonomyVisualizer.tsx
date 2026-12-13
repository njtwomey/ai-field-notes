import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'

type BiasTypeOption = 'historical' | 'representation' | 'measurement' | 'aggregation'

const BIAS_TYPE_OPTIONS: { value: BiasTypeOption; label: string }[] = [
  { value: 'representation', label: 'Representation Bias (Sampling imbalance: Buolamwini & Gebru 2018)' },
  { value: 'measurement', label: 'Measurement Bias (Faulty proxy label Y != true construct Y*)' },
  { value: 'aggregation', label: 'Aggregation Bias (Homogeneous model across heterogeneous groups)' },
  { value: 'historical', label: 'Historical Bias (World state disparity: Suresh & Guttag 2021)' },
]

export function DatasetBiasTaxonomyVisualizer() {
  const { values, set } = useParams({ biasType: 'representation' as BiasTypeOption, interventionLevel: 50 })

  const results = useMemo(() => {
    // Generate disparity curves across intervention strength t in [0, 100]
    const tGrid: number[] = []
    const disparityGrid: number[] = []

    for (let t = 0; t <= 100; t += 10) {
      tGrid.push(t)
      let disp = 0
      if (values.biasType === 'representation') {
        // Disparity drops sharply with stratified resampling & target collection
        disp = 35.0 * Math.exp(-0.03 * t) + 2.0
      } else if (values.biasType === 'measurement') {
        // Proxy measurement calibration requires metric redesign
        disp = 28.0 * (1.0 - 0.008 * t)
      } else if (values.biasType === 'aggregation') {
        // Multi-task or group-conditional modeling reduces aggregation gap
        disp = 32.0 * Math.exp(-0.025 * t) + 4.0
      } else {
        // Historical bias cannot be solved by data cleaning alone
        disp = 40.0 - 0.15 * t
      }
      disparityGrid.push(disp)
    }

    const t = values.interventionLevel
    let currentDisparity = 0
    let stage = ''
    let recommendedMitigation = ''

    if (values.biasType === 'representation') {
      currentDisparity = 35.0 * Math.exp(-0.03 * t) + 2.0
      stage = 'Data Collection / Sampling Stage (Mismatched P(X))'
      recommendedMitigation = 'Stratified oversampling, diverse benchmarking, targeted active learning'
    } else if (values.biasType === 'measurement') {
      currentDisparity = 28.0 * (1.0 - 0.008 * t)
      stage = 'Feature & Label Definition Stage (Proxy gap Y != Y*)'
      recommendedMitigation = 'Construct validity review, differential measurement calibration'
    } else if (values.biasType === 'aggregation') {
      currentDisparity = 32.0 * Math.exp(-0.025 * t) + 4.0
      stage = "Model Formulation & Pooling Stage (Simpson's paradox)"
      recommendedMitigation = 'Mixture-of-experts, group-conditioned heads, multi-task learning'
    } else {
      currentDisparity = 40.0 - 0.15 * t
      stage = 'Pre-Data Social Generation Stage (World state disparity)'
      recommendedMitigation = 'Outcome reweighting, counterfactual causal bounds, policy constraints'
    }

    return {
      tGrid,
      disparityGrid,
      currentT: t,
      currentDisparity,
      stage,
      recommendedMitigation,
    }
  }, [values.biasType, values.interventionLevel])

  const tk = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'subgroup disparity curve',
              x: results.tGrid,
              y: results.disparityGrid,
              colour: values.biasType === 'historical' ? tk.tab1 : tk.tab0,
              width: 2.5,
            },
          ]),
          points([
            {
              name: 'current intervention point',
              x: [results.currentT],
              y: [results.currentDisparity],
              colour: values.biasType === 'historical' ? tk.tab1 : tk.tab0,
              size: 6,
            },
          ]),
        ],
        {
          figure: fig,
          title: 'Disparity reduction under targeted stage interventions',
          x: { label: 'targeted mitigation intervention strength (%)', limits: [0, 100] as [number, number] },
          y: { label: 'subgroup error rate disparity gap (percentage points)', limits: [0, 45] as [number, number] },
        },
      ),
    [results, values, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Taxonomy of dataset bias and stages of entry across the ML lifecycle"
      caption="Deconstructing sources of dataset bias (Suresh & Guttag 2021). Representation bias enters during cohort sampling when minority demographics are under-sampled, causing sharp error spikes on underrepresented populations (e.g. Buolamwini & Gebru 2018). Measurement bias enters when chosen feature/label proxies deviate systematically across groups. Aggregation bias occurs when distinct subgroup relationships are collapsed into a single global model. Crucially, historical bias resides in the real world: perfect sampling and measurement will still replicate past social disparities unless explicitly counter-weighted."
      controls={
        <>
          <Select
            label="dataset bias mechanism"
            value={values.biasType}
            options={BIAS_TYPE_OPTIONS}
            onChange={(v) => set({ biasType: v })}
          />
          <NumberField
            label="targeted mitigation intervention strength (%)"
            value={values.interventionLevel}
            onChange={(v) => set({ interventionLevel: v })}
            min={0}
            max={100}
            step={10}
            integer
          />
        </>
      }
      readouts={[
        { label: 'lifecycle entry stage', value: results.stage },
        { label: 'subgroup error gap', value: `${results.currentDisparity.toFixed(1)}% discrepancy` },
        { label: 'recommended remedy', value: results.recommendedMitigation },
      ]}
    >
      <ResponsiveChart aspect={2} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
