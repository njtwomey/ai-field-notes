import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'

type SkewMechanism = 'reimplemented_logic' | 'batch_vs_streaming' | 'stale_caches' | 'different_defaults'

const SKEW_MECHANISM_OPTIONS: { value: SkewMechanism; label: string }[] = [
  { value: 'reimplemented_logic', label: 'Reimplemented Logic (Python training vs Java/C++ online serving)' },
  { value: 'batch_vs_streaming', label: 'Batch vs Streaming Aggregations (Complete batch vs partial watermark)' },
  { value: 'different_defaults', label: 'Different Default Handling (Imputed mean in train vs 0.0 online)' },
  { value: 'stale_caches', label: 'Stale Feature Store Caches (TTL lag between training logs and KV read)' },
]

export function TrainingServingSkewVisualizer() {
  const { values, set } = useParams({ skewMechanism: 'reimplemented_logic' as SkewMechanism, discrepancyPct: 10 })
  const { skewMechanism, discrepancyPct } = values

  const results = useMemo(() => {
    // Generate accuracy degradation curves across discrepancy delta in [0, 30]%
    const deltaGrid: number[] = []
    const degradationGrid: number[] = []

    for (let d = 0; d <= 30; d += 2) {
      deltaGrid.push(d)
      let deg = 0

      if (skewMechanism === 'reimplemented_logic') {
        // Severe non-linear degradation as logic divergence shifts decision boundary
        deg = 45.0 * (1.0 - Math.exp(-0.08 * d))
      } else if (skewMechanism === 'batch_vs_streaming') {
        deg = 35.0 * (1.0 - Math.exp(-0.06 * d))
      } else if (skewMechanism === 'different_defaults') {
        deg = 28.0 * (1.0 - Math.exp(-0.07 * d))
      } else {
        deg = 22.0 * (1.0 - Math.exp(-0.05 * d))
      }

      degradationGrid.push(deg)
    }

    const currentD = discrepancyPct
    let currentDeg = 0
    let psiScore = 0
    let mitigation = ''

    if (skewMechanism === 'reimplemented_logic') {
      currentDeg = 45.0 * (1.0 - Math.exp(-0.08 * currentD))
      psiScore = 0.02 + (currentD / 30) * 0.45
      mitigation = 'Single Source of Truth: compile feature logic via shared C++/Rust or ONNX pipeline'
    } else if (skewMechanism === 'batch_vs_streaming') {
      currentDeg = 35.0 * (1.0 - Math.exp(-0.06 * currentD))
      psiScore = 0.01 + (currentD / 30) * 0.38
      mitigation = 'Unified Streaming Engine: compute both offline and online views via Apache Beam/Flink'
    } else if (skewMechanism === 'different_defaults') {
      currentDeg = 28.0 * (1.0 - Math.exp(-0.07 * currentD))
      psiScore = 0.03 + (currentD / 30) * 0.32
      mitigation = 'Serialized Imputer Artifacts: bundle Scikit-Learn/TFDV imputer parameters into model pipeline'
    } else {
      currentDeg = 22.0 * (1.0 - Math.exp(-0.05 * currentD))
      psiScore = 0.01 + (currentD / 30) * 0.25
      mitigation = 'Point-in-Time Joins & TTL Alignment: synchronise feature store snapshots with inference logs'
    }

    return {
      deltaGrid,
      degradationGrid,
      currentD,
      currentDeg,
      psiScore,
      mitigation,
    }
  }, [skewMechanism, discrepancyPct])

  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'accuracy degradation curve',
              x: results.deltaGrid,
              y: results.degradationGrid,
              colour: results.psiScore > 0.25 ? t.tab1 : t.tab0,
              width: 2.5,
            },
          ]),
          points([
            {
              name: 'current operating discrepancy',
              x: [results.currentD],
              y: [results.currentDeg],
              colour: results.psiScore > 0.25 ? t.tab1 : t.tab0,
              size: 6,
            },
          ]),
        ],
        {
          figure: fig,
          title: 'Model performance loss vs feature discrepancy $\\delta$',
          x: { label: 'feature discrepancy magnitude $\\delta$ (%)', limits: [0, 30] },
          y: { label: 'model accuracy loss (% degradation)', limits: [0, 50] },
        },
      ),
    [results, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Training-serving skew: feature divergence mechanisms and model performance degradation"
      caption="The loss of model accuracy against the size $\delta$ of the discrepancy between a feature's training and serving values (blue), from an illustrative saturating curve for each cause of skew chosen with the selector: reimplemented logic, which saturates near 45%, batch against streaming aggregation, different default values, and stale caches, which saturates near 22%. The marker shows the chosen discrepancy; the curve and marker turn orange once the population stability index (PSI) in the readouts passes 0.25. At the default $\delta = 10\%$, reimplemented logic costs 25% of the accuracy."
      controls={
        <>
          <Select
            label="skew root cause mechanism"
            value={skewMechanism}
            options={SKEW_MECHANISM_OPTIONS}
            onChange={(v) => set({ skewMechanism: v })}
          />
          <NumberField
            label="feature value discrepancy magnitude $\delta$ (%)"
            value={discrepancyPct}
            onChange={(v) => set({ discrepancyPct: v })}
            min={0}
            max={30}
            step={2}
            integer
          />
        </>
      }
      readouts={[
        { label: 'performance degradation', value: `${results.currentDeg.toFixed(1)}% loss` },
        {
          label: 'distributional drift (PSI)',
          value: `${results.psiScore.toFixed(3)} (${results.psiScore > 0.25 ? 'Critical Drift' : 'Acceptable'})`,
        },
        { label: 'recommended remedy', value: results.mitigation },
      ]}
    >
      <ResponsiveChart aspect={2} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
