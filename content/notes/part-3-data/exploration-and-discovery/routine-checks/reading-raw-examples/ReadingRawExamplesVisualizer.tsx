import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'

type DistributionPatternOption = 'bimodal_empty_center' | 'sentinel_pollution'

const DISTRIBUTION_PATTERN_OPTIONS: { value: DistributionPatternOption; label: string }[] = [
  { value: 'bimodal_empty_center', label: 'Bimodal Mixture (Mean = 50, but zero mass at center)' },
  { value: 'sentinel_pollution', label: 'Sentinel Code Pollution (-999 values hidden by aggregations)' },
]

type InspectionLensOption = 'naive_head' | 'random_sample' | 'extrema_inspection'

const INSPECTION_LENS_OPTIONS: { value: InspectionLensOption; label: string }[] = [
  { value: 'naive_head', label: 'df.head(5) (First 5 rows sorted by ID: Looks perfectly normal)' },
  { value: 'random_sample', label: 'Random Sampling (Draws from high-density modes, misses bugs)' },
  { value: 'extrema_inspection', label: 'Extrema Inspection (Min/Max slices: Instantly exposes flaws)' },
]

export function ReadingRawExamplesVisualizer() {
  const { values, set } = useParams({
    distributionPattern: 'bimodal_empty_center' as DistributionPatternOption,
    inspectionLens: 'extrema_inspection' as InspectionLensOption,
  })

  const results = useMemo(() => {
    const xGrid: number[] = []
    const densityCurve: number[] = []

    // 100 points grid in [0 .. 100]
    for (let x = 0; x <= 100; x += 1) {
      xGrid.push(x)
      let d = 0
      if (values.distributionPattern === 'bimodal_empty_center') {
        // Two peaks at 20 and 80, zero mass at 50
        const d1 = Math.exp(-0.5 * Math.pow((x - 25) / 8, 2))
        const d2 = Math.exp(-0.5 * Math.pow((x - 75) / 8, 2))
        d = (d1 + d2) * 20.0
      } else {
        // Normal peak at 52, but sentinel cliff at 0
        const d1 = Math.exp(-0.5 * Math.pow((x - 52) / 12, 2))
        const dSentinel = x <= 3 ? 1.5 : 0
        d = (d1 + dSentinel) * 25.0
      }
      densityCurve.push(d)
    }

    // Sampled points depending on inspection lens
    let sampledX: number[] = []
    let sampledY: number[] = []
    let flawDetected = ''

    if (values.distributionPattern === 'bimodal_empty_center') {
      if (values.inspectionLens === 'naive_head') {
        sampledX = [23, 25, 27, 24, 26]
        sampledY = sampledX.map(() => 15.0)
        flawDetected = 'Missed: Looks like a single cluster around 25'
      } else if (values.inspectionLens === 'random_sample') {
        sampledX = [22, 26, 74, 78, 24, 76]
        sampledY = sampledX.map(() => 15.0)
        flawDetected = 'Partial: Sees two clusters, but missed empty gap rationale'
      } else {
        // Extrema inspection pulls min, median, max
        sampledX = [5, 25, 50, 75, 95]
        sampledY = [2.0, 19.5, 0.1, 19.5, 2.0]
        flawDetected = 'Exposed: Mean=50 sits in a complete vacuum of zero data!'
      }
    } else {
      // Sentinel pollution
      if (values.inspectionLens === 'naive_head') {
        sampledX = [48, 52, 55, 50, 53]
        sampledY = sampledX.map(() => 20.0)
        flawDetected = 'Missed: Clean values near 50'
      } else if (values.inspectionLens === 'random_sample') {
        sampledX = [45, 50, 54, 58, 62]
        sampledY = sampledX.map(() => 20.0)
        flawDetected = 'Missed: 98% of data is clean, random sample missed sentinels'
      } else {
        sampledX = [0, 40, 52, 70, 99]
        sampledY = [35.0, 15.0, 25.0, 10.0, 1.0]
        flawDetected = 'Exposed: Sentinel value -999 (coded as 0) spotted at minimum boundary!'
      }
    }

    return {
      xGrid,
      densityCurve,
      sampledX,
      sampledY,
      flawDetected,
    }
  }, [values.distributionPattern, values.inspectionLens])

  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'True Feature Density', x: results.xGrid, y: results.densityCurve, colour: t.tab0, width: 2.5 },
          ]),
          points([
            { name: 'Inspected Raw Examples', x: results.sampledX, y: results.sampledY, colour: t.tab1, size: 8 },
          ]),
        ],
        {
          figure: fig,
          title: 'Underlying Data Distribution vs Inspected Instances',
          x: { label: 'Feature Measurement Value X (Aggregate Mean = 50.0)', limits: [0, 100] as [number, number] },
          y: { label: 'Density / Sample Frequency', limits: [0, 42] as [number, number] },
        },
      ),
    [results, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="What Aggregates Conceal: Diagnosing Pathologies by Reading Raw Examples"
      caption="Summary statistics such as the mean and variance conceal pathologies: two separated clusters with an empty centre, or a central peak polluted by sentinel values at the boundary. The blue curve is the feature's density and the orange points are the raw examples the chosen inspection strategy shows. Inspecting raw examples at the extrema exposes the sentinels."
      controls={
        <>
          <Select
            label="data distribution pathology"
            value={values.distributionPattern}
            options={DISTRIBUTION_PATTERN_OPTIONS}
            onChange={(v) => set({ distributionPattern: v })}
          />
          <Select
            label="inspection strategy"
            value={values.inspectionLens}
            options={INSPECTION_LENS_OPTIONS}
            onChange={(v) => set({ inspectionLens: v })}
          />
        </>
      }
      readouts={[
        { label: 'Aggregate Mean', value: '50.0 (Unchanged across pathologies)' },
        { label: 'Aggregate Std', value: '15.0 (Unchanged across pathologies)' },
        { label: 'Diagnostic Result', value: results.flawDetected },
        {
          label: 'Methodology',
          value: values.inspectionLens === 'extrema_inspection' ? 'Extrema sampling active' : 'Blind to boundary bugs',
        },
      ]}
    >
      <ResponsiveChart aspect={2} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
