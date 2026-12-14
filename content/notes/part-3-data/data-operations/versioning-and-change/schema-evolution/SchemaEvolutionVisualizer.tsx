import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'

type ChangeCategory = 'column_rename' | 'unit_change' | 'enum_change' | 'backfill'

const CHANGE_CATEGORY_OPTIONS: { value: ChangeCategory; label: string }[] = [
  { value: 'unit_change', label: 'Unit Scale Change (e.g. seconds to milliseconds: 1,000x numerical shift)' },
  { value: 'column_rename', label: 'Renamed / Removed Column (Silent null defaults: Breck et al. 2017)' },
  { value: 'enum_change', label: 'Enumeration / Category Mutation (New category becomes unmapped zero-vector)' },
  { value: 'backfill', label: 'Historical Backfill Discontinuity (Point-in-time boundary mismatch)' },
]

export function SchemaEvolutionVisualizer() {
  const { values, set } = useParams({ changeCategory: 'unit_change' as ChangeCategory, affectedTraffic: 50 })
  const { changeCategory, affectedTraffic } = values

  const results = useMemo(() => {
    // Generate prediction distortion curves across affected traffic p in [10, 100]%
    const pGrid: number[] = []
    const distortionGrid: number[] = []

    for (let p = 10; p <= 100; p += 10) {
      pGrid.push(p)
      let dist = 0

      if (changeCategory === 'unit_change') {
        // Massive numerical distortion directly scales with affected traffic
        dist = Math.min(100, p * 0.95)
      } else if (changeCategory === 'column_rename') {
        // Missing column imputed with default zeros/means degrades model
        dist = Math.min(100, p * 0.65)
      } else if (changeCategory === 'enum_change') {
        // OOV categories lose categorical signal
        dist = Math.min(100, p * 0.42)
      } else {
        // Backfill boundary creates step-function discontinuity
        dist = Math.min(100, p * 0.55)
      }

      distortionGrid.push(dist)
    }

    const p = affectedTraffic
    let currentDist = 0
    let compatibilityStatus = ''
    let contractDefense = ''

    if (changeCategory === 'unit_change') {
      currentDist = Math.min(100, p * 0.95)
      compatibilityStatus = 'Breaking Change (Silent 1,000x numerical magnitude shift)'
      contractDefense = 'Semantic Contracts: Data quality assertion validates physical units & ranges'
    } else if (changeCategory === 'column_rename') {
      currentDist = Math.min(100, p * 0.65)
      compatibilityStatus = 'Breaking Change (Downstream readers observe 100% null values)'
      contractDefense = 'Schema Registry: Enforce backward compatibility (reject unaliased drops)'
    } else if (changeCategory === 'enum_change') {
      currentDist = Math.min(100, p * 0.42)
      compatibilityStatus = 'Partially Compatible (New enum values map to unknown category)'
      contractDefense = 'Enum Schemas: Strict domain constraints alert on unmapped tokens'
    } else {
      currentDist = Math.min(100, p * 0.55)
      compatibilityStatus = 'Temporal Boundary Skew (Historical training data differs from live stream)'
      contractDefense = 'Point-in-Time Audits: Verify backfilled timestamps align with original logging'
    }

    return {
      pGrid,
      distortionGrid,
      currentP: p,
      currentDist,
      compatibilityStatus,
      contractDefense,
    }
  }, [changeCategory, affectedTraffic])

  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'prediction distortion curve (%)',
              x: results.pGrid,
              y: results.distortionGrid,
              colour: results.currentDist > 50 ? t.tab1 : t.tab0,
              width: 2.5,
            },
          ]),
          points([
            {
              name: 'current traffic operating point',
              x: [results.currentP],
              y: [results.currentDist],
              colour: results.currentDist > 50 ? t.tab1 : t.tab0,
              size: 6,
            },
          ]),
        ],
        {
          figure: fig,
          title: 'Model prediction distortion vs affected traffic fraction',
          x: { label: 'affected production traffic (%)', limits: [10, 100] },
          y: { label: 'model prediction error rate / distortion (%)', limits: [0, 105] },
        },
      ),
    [results, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Schema evolution: mutation failure modes and downstream model distortion"
      caption="Prediction distortion against the share of production traffic a schema change affects, from an illustrative linear curve for each kind of change chosen with the selector: a change of unit, such as seconds to milliseconds, distorts 95% of the affected predictions, a renamed or removed column 65%, a historical backfill 55% and a new category 42%. The marker shows the chosen share; the curve and marker turn orange once the distortion passes 50%. None of these changes raises an error in the pipeline; the readouts name the contract that would catch each one."
      controls={
        <>
          <Select
            label="schema mutation type"
            value={changeCategory}
            options={CHANGE_CATEGORY_OPTIONS}
            onChange={(v) => set({ changeCategory: v })}
          />
          <NumberField
            label="fraction of production traffic affected by schema change (%)"
            value={affectedTraffic}
            onChange={(v) => set({ affectedTraffic: v })}
            min={10}
            max={100}
            step={10}
            integer
          />
        </>
      }
      readouts={[
        { label: 'compatibility classification', value: results.compatibilityStatus },
        { label: 'prediction distortion', value: `${results.currentDist.toFixed(1)}% error rate` },
        { label: 'governance defense', value: results.contractDefense },
      ]}
    >
      <ResponsiveChart aspect={2} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
