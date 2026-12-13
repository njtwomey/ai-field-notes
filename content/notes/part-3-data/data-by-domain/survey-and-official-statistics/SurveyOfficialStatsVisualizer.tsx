import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'

type EstimationMethod = 'unweighted' | 'horvitz_thompson'

const ESTIMATION_METHOD_OPTIONS: { value: EstimationMethod; label: string }[] = [
  { value: 'unweighted', label: 'Naive Unweighted Sample Mean (IID Assumption)' },
  { value: 'horvitz_thompson', label: 'Horvitz-Thompson Survey-Weighted Estimator' },
]

export function SurveyOfficialStatsVisualizer() {
  const tokens = useTokens()
  const { values, set } = useParams({ estimationMethod: 'unweighted' as EstimationMethod, sampleRuralShare: 0.45 })

  const results = useMemo(() => {
    // True population proportions:
    // Stratum A (Urban / Majority): 80% of pop, Mean income = 65,000 USD
    // Stratum B (Rural / Minority): 20% of pop, Mean income = 40,000 USD
    const popShareA = 0.8
    const popShareB = 0.2
    const meanA = 65.0
    const meanB = 40.0

    const truePopMean = popShareA * meanA + popShareB * meanB // 60.0k

    // Sample composition:
    const sB = values.sampleRuralShare
    const sA = 1.0 - sB

    // Inclusion probabilities / sampling weights:
    // wA ~ popShareA / sA, wB ~ popShareB / sB
    const wA = popShareA / sA
    const wB = popShareB / sB

    // Unweighted sample mean:
    const unweightedMean = sA * meanA + sB * meanB

    // Weighted Horvitz-Thompson mean:
    const htMean = (sA * wA * meanA + sB * wB * meanB) / (sA * wA + sB * wB)

    const estimatedMean = values.estimationMethod === 'unweighted' ? unweightedMean : htMean
    const biasError = Math.abs(estimatedMean - truePopMean)

    // Sweep across possible sample shares [0.1 .. 0.6] to plot estimated mean vs rural sample share
    const shareGrid: number[] = []
    const unweightedCurve: number[] = []
    const htCurve: number[] = []

    for (let s = 0.1; s <= 0.6; s += 0.02) {
      shareGrid.push(s * 100.0)
      const curSa = 1.0 - s
      unweightedCurve.push(curSa * meanA + s * meanB)
      htCurve.push(truePopMean) // HT is consistently unbiased across sample designs
    }

    return {
      truePopMean,
      estimatedMean,
      biasError,
      wA,
      wB,
      shareGrid,
      unweightedCurve,
      htCurve,
      currentSharePct: values.sampleRuralShare * 100.0,
    }
  }, [values.estimationMethod, values.sampleRuralShare])

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'Horvitz-Thompson Design-Weighted Mean',
              x: results.shareGrid,
              y: results.htCurve,
              colour: tokens.tab0,
              width: 2.5,
            },
            {
              name: 'Naive Unweighted Mean',
              x: results.shareGrid,
              y: results.unweightedCurve,
              colour: tokens.tab2,
              width: 2,
              dash: 'dashed',
            },
          ]),
          points([
            {
              name: 'Current Sample Selection',
              x: [results.currentSharePct],
              y: [results.estimatedMean],
              colour: values.estimationMethod === 'unweighted' ? tokens.tab1 : tokens.tab0,
              size: 8,
            },
          ]),
        ],
        {
          figure: fig,
          title: 'Estimator Sensitivity to Disproportionate Stratification',
          x: {
            label: 'Oversampled Stratum Share in Sample (%) [True Pop = 20%]',
            limits: [8, 62],
          },
          y: {
            label: 'Estimated Metric Mean (k USD)',
            limits: [45, 68],
          },
        },
      ),
    [results, values, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Complex Survey Design Weights and Horvitz-Thompson Calibration"
      caption="Official statistical agencies deliberately oversample small strata to ensure subgroup precision. Treating survey microdata as unweighted IID observations produces massive bias, whereas Horvitz-Thompson inverse-probability weighting recovers the true population mean."
      controls={
        <>
          <Select
            width="fill"
            label="estimator type"
            value={values.estimationMethod}
            onChange={(v) => set({ estimationMethod: v })}
            options={ESTIMATION_METHOD_OPTIONS}
          />
          <NumberField
            label="sample share of oversampled stratum (true pop share = 20%)"
            value={values.sampleRuralShare}
            onChange={(v) => set({ sampleRuralShare: v })}
            min={0.1}
            max={0.6}
            step={0.05}
          />
        </>
      }
      readouts={[
        { label: 'True Population Benchmark', value: `${results.truePopMean.toFixed(1)}k USD` },
        {
          label: 'Estimated Sample Mean',
          value: `${results.estimatedMean.toFixed(1)}k USD (${results.biasError > 0.1 ? 'Biased' : 'Unbiased'})`,
        },
        { label: 'Estimation Bias Delta', value: `${results.biasError.toFixed(2)}k USD` },
        { label: 'Design Weight Ratio ($w_U / w_R$)', value: `${(results.wA / results.wB).toFixed(2)}x` },
      ]}
    >
      <ResponsiveChart aspect={2} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
