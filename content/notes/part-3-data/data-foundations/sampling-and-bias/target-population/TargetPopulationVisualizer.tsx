import { useCallback, useMemo } from 'react'
import { normal } from 'omai-engine/dists'
import { item } from 'omai-engine/tensor'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'

type WeightingMode = 'unweighted' | 'importance_weighted'

const WEIGHTING_MODE_OPTIONS: { value: WeightingMode; label: string }[] = [
  { value: 'unweighted', label: 'Naive Internal Validation (Uniform Sample Weighting)' },
  {
    value: 'importance_weighted',
    label: 'Importance-Weighted Transport (Sugiyama et al. 2007: $w(x) = P_t(x)/P_s(x)$)',
  },
]

export function TargetPopulationVisualizer() {
  const { values, set } = useParams({ weightingMode: 'unweighted' as WeightingMode, targetMeanShift: 52 })

  const results = useMemo(() => {
    const xGrid: number[] = []
    const sourceDensity: number[] = []
    const targetDensity: number[] = []
    const errorProfile: number[] = []

    const muSource = 32.0
    const sigSource = 8.0

    const muTarget = values.targetMeanShift
    const sigTarget = 10.0

    const sourceLaw = normal(muSource, sigSource)
    const targetLaw = normal(muTarget, sigTarget)

    let internalErrorAcc = 0
    let targetErrorAcc = 0
    let weightedErrorAcc = 0
    let totalSourceW = 0
    let totalTargetW = 0
    let totalWeightedW = 0

    for (let x = 15; x <= 80; x += 1) {
      xGrid.push(x)

      const ps = item(sourceLaw.prob(x))
      const pt = item(targetLaw.prob(x))

      // Model error rate escalates outside training support: low error in 20-40, high in 50-80
      const err = 0.03 + 0.35 / (1.0 + Math.exp(-0.15 * (x - 48)))

      sourceDensity.push(ps * 100.0) // scaled for visualizer plot
      targetDensity.push(pt * 100.0)
      errorProfile.push(err * 100.0)

      internalErrorAcc += err * ps
      totalSourceW += ps

      targetErrorAcc += err * pt
      totalTargetW += pt

      // Importance weight: w = pt / max(ps, 1e-6)
      const w = Math.min(15.0, pt / Math.max(ps, 1e-4))
      weightedErrorAcc += err * ps * w
      totalWeightedW += ps * w
    }

    const internalErrorPct = (internalErrorAcc / totalSourceW) * 100.0
    const trueTargetErrorPct = (targetErrorAcc / totalTargetW) * 100.0
    const estimatedErrorPct =
      values.weightingMode === 'importance_weighted' ? (weightedErrorAcc / totalWeightedW) * 100.0 : internalErrorPct

    const gap = Math.abs(trueTargetErrorPct - estimatedErrorPct)

    return {
      xGrid,
      sourceDensity,
      targetDensity,
      errorProfile,
      internalErrorPct,
      trueTargetErrorPct,
      estimatedErrorPct,
      gap,
    }
  }, [values.targetMeanShift, values.weightingMode])

  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'Study Sample $P_{\\mathrm{source}}(x)$',
              x: results.xGrid,
              y: results.sourceDensity,
              colour: t.tab0,
              width: 2.5,
            },
          ]),
          lines([
            {
              name: 'Target Population $P_{\\mathrm{target}}(x)$',
              x: results.xGrid,
              y: results.targetDensity,
              colour: t.tab2,
              width: 2.5,
            },
          ]),
          lines([
            {
              name: 'Model Pointwise Error Rate (%)',
              x: results.xGrid,
              y: results.errorProfile,
              colour: t.tab1,
              width: 1.8,
              dash: 'dashed',
            },
          ]),
        ],
        {
          figure: fig,
          title: 'Study Sample Distribution vs Deployed Target Support',
          x: { label: 'Demographic Feature $x$ (Age Bracket)', limits: [15, 80] },
          y: { label: 'Density / Error Rate (%)', limits: [0, 42] },
        },
      ),
    [results, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Target Population Shift and the Transportability Gap"
      caption="The age distribution of a study sample (blue, mean 32, standard deviation 8) and of the target population a model is deployed on (green, standard deviation 10, mean set by the field), with the model's error rate at each age (orange, dashed), which rises past age 48. At the default target mean of 52 the error over the study sample is 7.5% and over the target population 24.1%. Importance weighting of the study sample by $w(x) = P_t(x) / P_s(x)$, capped at 15, raises the estimate to 18.2%: closer, but short, because the sample holds few people of the target's ages."
      controls={
        <>
          <Select
            label="evaluation regime"
            value={values.weightingMode}
            options={WEIGHTING_MODE_OPTIONS}
            onChange={(v) => set({ weightingMode: v })}
          />
          <NumberField
            label="target population mean age (study sample mean = 32)"
            value={values.targetMeanShift}
            onChange={(v) => set({ targetMeanShift: v })}
            min={30}
            max={65}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'Internal Validation Loss', value: `${results.internalErrorPct.toFixed(1)}%` },
        { label: 'True Deployed Target Loss', value: `${results.trueTargetErrorPct.toFixed(1)}%` },
        {
          label: 'Estimated Evaluation',
          value: `${results.estimatedErrorPct.toFixed(1)}% (${results.gap < 1.5 ? 'Calibrated' : 'Severe Blindspot'})`,
        },
        {
          label: 'Transport Gap',
          value: `+${(results.trueTargetErrorPct - results.internalErrorPct).toFixed(1)}% real-world degradation`,
        },
      ]}
    >
      <ResponsiveChart aspect={2} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
