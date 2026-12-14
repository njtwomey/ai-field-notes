import { useCallback, useMemo } from 'react'
import { radarChart } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, Select, useParams, useTokens } from 'omai-render/react'

const DOMAIN_PRESETS = {
  clinical: {
    label: 'clinical trial biostatistics',
    accuracy: 98,
    completeness: 95,
    consistency: 96,
    validity: 98,
    uniqueness: 99,
    timeliness: 50,
  },
  fraud: {
    label: 'real-time fraud scoring',
    accuracy: 92,
    completeness: 72,
    consistency: 85,
    validity: 90,
    uniqueness: 90,
    timeliness: 98,
  },
  llm_pretraining: {
    label: 'web corpus LLM pre-training',
    accuracy: 82,
    completeness: 60,
    consistency: 70,
    validity: 78,
    uniqueness: 96,
    timeliness: 65,
  },
  accounting: {
    label: 'financial ledger auditing',
    accuracy: 99,
    completeness: 99,
    consistency: 100,
    validity: 99,
    uniqueness: 100,
    timeliness: 80,
  },
} as const

type PresetKey = keyof typeof DOMAIN_PRESETS

const PRESET_OPTIONS: { value: PresetKey; label: string }[] = [
  { value: 'clinical', label: 'clinical trial biostatistics' },
  { value: 'fraud', label: 'real-time fraud scoring' },
  { value: 'llm_pretraining', label: 'web corpus LLM pre-training' },
  { value: 'accounting', label: 'financial ledger auditing' },
]

const WEIGHTS = [
  { key: 'accuracy', name: 'Accuracy', weight: 0.8, desc: 'Fidelity to ground truth reality' },
  { key: 'completeness', name: 'Completeness', weight: 1.2, desc: 'Proportion of non-missing values' },
  { key: 'consistency', name: 'Consistency', weight: 1.0, desc: 'Absence of logical contradiction' },
  { key: 'validity', name: 'Validity', weight: 0.9, desc: 'Adherence to syntax and domain bounds' },
  { key: 'uniqueness', name: 'Uniqueness', weight: 1.1, desc: 'Absence of duplicate entity records' },
  { key: 'timeliness', name: 'Timeliness', weight: 0.3, desc: 'Freshness at inference time' },
] as const

/** Each dimension's score: the profile (set at a budget of 50) shifted by the budget, clamped to [20, 100]. */
function scoreDimensions(preset: PresetKey, effort: number) {
  const p = DOMAIN_PRESETS[preset]
  const boost = (effort - 50) * 0.15
  return WEIGHTS.map((w) => ({
    name: w.name,
    desc: w.desc,
    score: Math.min(100, Math.max(20, p[w.key] + boost * w.weight)),
  }))
}

export function DataQualityDimensionsRadar() {
  const { values, set } = useParams({ preset: 'clinical' as PresetKey, cleaningEffort: 60 })

  const results = useMemo(() => {
    const dims = scoreDimensions(values.preset, values.cleaningEffort)
    const baseline = scoreDimensions(values.preset, 0)
    const avgScore = dims.reduce((a, b) => a + b.score, 0) / dims.length
    const bottleneck = [...dims].sort((a, b) => a.score - b.score)[0]
    return { dims, baseline, avgScore, bottleneck }
  }, [values.preset, values.cleaningEffort])

  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      radarChart(
        [
          { name: 'no cleaning budget', values: results.baseline.map((d) => d.score), colour: t.muted },
          { name: 'chosen cleaning budget', values: results.dims.map((d) => d.score), colour: t.tab0 },
        ],
        {
          figure: fig,
          indicators: results.dims.map((d) => ({ name: d.name, min: 0, max: 100 })),
          highlight: 'chosen cleaning budget',
        },
      ),
    [results, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The six dimensions of data quality across machine learning workloads"
      caption="Scores out of 100 on six dimensions of data quality (accuracy, completeness, consistency, validity, uniqueness and timeliness) for four workloads chosen with the selector, from illustrative profiles: blue at the chosen cleaning budget, grey with no budget. The cleaning budget raises every score, timeliness least; the readouts name the lowest-scoring dimension. Clinical trials score highest on uniqueness, accuracy and validity and lowest on timeliness; fraud scoring is strongest on timeliness and weakest on completeness; web-corpus pre-training is strongest on uniqueness and weakest on completeness."
      controls={
        <>
          <Select
            label="workload profile"
            value={values.preset}
            options={PRESET_OPTIONS}
            onChange={(v) => set({ preset: v })}
          />
          <NumberField
            label="allocated cleaning budget"
            value={values.cleaningEffort}
            onChange={(v) => set({ cleaningEffort: v })}
            min={0}
            max={100}
            step={5}
            integer
          />
        </>
      }
      readouts={[
        { label: 'composite quality', value: `${results.avgScore.toFixed(1)} / 100` },
        { label: 'workload bottleneck', value: `${results.bottleneck.name} (${results.bottleneck.score.toFixed(0)}%)` },
        { label: 'critical dimension', value: results.bottleneck.desc },
      ]}
    >
      <ResponsiveChart aspect={1.6} narrowAspect={1} build={build} />
    </FigureFrame>
  )
}
