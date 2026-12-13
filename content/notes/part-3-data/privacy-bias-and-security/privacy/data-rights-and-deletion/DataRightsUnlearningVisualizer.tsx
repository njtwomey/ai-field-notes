import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'

type UnlearningStrategy = 'database_only' | 'exact_scratch' | 'sisa_sharded' | 'influence_approx'

const UNLEARNING_STRATEGY_OPTIONS: { value: UnlearningStrategy; label: string }[] = [
  { value: 'sisa_sharded', label: 'SISA Sharded Retraining (Exact unlearning at 10% compute: Bourtoule 2021)' },
  { value: 'exact_scratch', label: 'Exact Full Retraining (100% compute overhead per batch)' },
  { value: 'influence_approx', label: 'Approximate Influence Scrubbing (Hessian inversion: Koh 2017)' },
  { value: 'database_only', label: 'Database Deletion Only (Model retains memory: Non-compliant)' },
]

export function DataRightsUnlearningVisualizer() {
  const { values, set } = useParams({
    unlearningStrategy: 'sisa_sharded' as UnlearningStrategy,
    deletionRequests: 50,
  })

  const results = useMemo(() => {
    // Generate Pareto trade-off curve across batch request sizes K in [10, 200]
    const kGrid: number[] = []
    const computeCostGrid: number[] = []

    for (let k = 10; k <= 200; k += 10) {
      kGrid.push(k)
      let cost = 0
      if (values.unlearningStrategy === 'database_only') {
        cost = 0.5
      } else if (values.unlearningStrategy === 'exact_scratch') {
        cost = 100.0 // Full retraining required
      } else if (values.unlearningStrategy === 'sisa_sharded') {
        // SISA: roughly 1/S of training cost per affected shard
        cost = Math.min(100, 6.0 + (k / 200) * 14.0)
      } else {
        // Influence scrubbing: fast gradient step
        cost = 2.5 + (k / 200) * 4.0
      }
      computeCostGrid.push(cost)
    }

    const K = values.deletionRequests
    let currentCost = 0
    let miaVulnerability = 0
    let complianceStatus = 'Compliant'

    if (values.unlearningStrategy === 'database_only') {
      currentCost = 0.5
      miaVulnerability = 96.5 // Subject still easily re-identified from model weights!
      complianceStatus = 'Illegal Non-Compliance (Parametric Memory Retained)'
    } else if (values.unlearningStrategy === 'exact_scratch') {
      currentCost = 100.0
      miaVulnerability = 50.0 // Baseline random guess
      complianceStatus = 'Full Exact Compliance (Provably Erased)'
    } else if (values.unlearningStrategy === 'sisa_sharded') {
      currentCost = 6.0 + (K / 200) * 14.0
      miaVulnerability = 50.0 // SISA guarantees exact retraining of affected shard
      complianceStatus = 'Full Exact Compliance (Sharded Partitioning)'
    } else {
      currentCost = 2.5 + (K / 200) * 4.0
      miaVulnerability = 53.5 // Residual trace minimal
      complianceStatus = 'Certified Approximate Compliance'
    }

    return {
      kGrid,
      computeCostGrid,
      currentCost,
      miaVulnerability,
      complianceStatus,
      currentK: K,
    }
  }, [values.unlearningStrategy, values.deletionRequests])

  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'computational cost curve (% full training)',
              x: results.kGrid,
              y: results.computeCostGrid,
              colour: values.unlearningStrategy === 'exact_scratch' ? t.tab1 : t.tab0,
              width: 2.5,
            },
          ]),
          points([
            {
              name: 'current deletion request operating point',
              x: [results.currentK],
              y: [results.currentCost],
              colour: values.unlearningStrategy === 'exact_scratch' ? t.tab1 : t.tab0,
              size: 6,
            },
          ]),
        ],
        {
          figure: fig,
          title: 'Unlearning compute cost as deletion requests scale',
          x: { label: 'cumulative deletion requests (data points to unlearn)', limits: [0, 200] },
          y: { label: 'relative computational unlearning cost (% of full training)', limits: [0, 110] },
        },
      ),
    [results, values, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Data rights, erasure requests, and machine unlearning architectures"
      caption="Evaluating machine unlearning architectures under Article 17 erasure requests. Merely deleting rows from database tables leaves parametric memory intact, exposing subjects to membership inference attacks (MIA accuracy > 95%). Full retraining from scratch guarantees unlearning but incurs 100% compute cost per request. The SISA (Sharded, Isolated, Sliced, Aggregated) architecture achieves provably exact unlearning while reducing retraining compute by ~85%."
      controls={
        <>
          <Select
            label="erasure execution method"
            value={values.unlearningStrategy}
            options={UNLEARNING_STRATEGY_OPTIONS}
            onChange={(v) => set({ unlearningStrategy: v })}
          />
          <NumberField
            label="cumulative erasure requests (DSAR rows)"
            value={values.deletionRequests}
            onChange={(v) => set({ deletionRequests: v })}
            min={10}
            max={200}
            step={10}
            integer
          />
        </>
      }
      readouts={[
        { label: 'computational cost', value: `${results.currentCost.toFixed(1)}% of full training` },
        {
          label: 'membership inference vulnerability',
          value: `${results.miaVulnerability.toFixed(1)}% MIA accuracy (50% = random)`,
        },
        { label: 'regulatory compliance', value: results.complianceStatus },
      ]}
    >
      <ResponsiveChart aspect={2} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
