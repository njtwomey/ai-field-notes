import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'

type DiscoveryType = 'joinable' | 'unionable' | 'fanout'

const DISCOVERY_TYPE_OPTIONS: { value: DiscoveryType; label: string }[] = [
  { value: 'joinable', label: 'Joinable Table Search (MinHash Containment & Overlap)' },
  { value: 'unionable', label: 'Unionable Table Search (Schema & Semantic Alignment)' },
  { value: 'fanout', label: 'Data Augmentation Risk (1-to-N Join Fan-Out Inflation)' },
]

export function DatasetSearchVisualizer() {
  const { values: state, set } = useParams({
    discoveryType: 'joinable' as DiscoveryType,
    containmentCutoff: 0.7,
    fanoutMultiplier: 2.5,
  })

  const { discoveryType, containmentCutoff, fanoutMultiplier } = state

  const results = useMemo(() => {
    if (discoveryType === 'joinable') {
      // 5 candidate data lake tables evaluated against query key (postal_code)
      // T1: Regional Demographics (Containment 0.95, Jaccard 0.82)
      // T2: Meteorological Weather (Containment 0.78, Jaccard 0.65)
      // T3: Real Estate Valuations (Containment 0.72, Jaccard 0.58)
      // T4: Internal Employee Roster (Containment 0.14, Jaccard 0.06)
      // T5: Mobile Telemetry Beacons (Containment 0.05, Jaccard 0.02)
      const tables = [1, 2, 3, 4, 5]
      const containmentScores = [0.95, 0.78, 0.72, 0.14, 0.05]
      const threshLine = tables.map(() => containmentCutoff)

      const qualified = containmentScores.filter((s) => s >= containmentCutoff).length

      return {
        x: tables,
        y: containmentScores,
        baseline: threshLine,
        qualified,
        diagnostic: `${qualified} tables pass containment threshold; suitable for feature enrichment joins`,
      }
    } else if (discoveryType === 'unionable') {
      // 5 candidate tables evaluated for unionability (semantic type compatibility & schema match)
      // T1: 2025 Transaction Archive (Unionability 0.98)
      // T2: Partner Retail Stream (Unionability 0.85)
      // T3: Mobile App Event Dump (Unionability 0.62)
      // T4: Inventory Stock Ledger (Unionability 0.22)
      // T5: System Access Logs (Unionability 0.04)
      const tables = [1, 2, 3, 4, 5]
      const unionScores = [0.98, 0.85, 0.62, 0.22, 0.04]
      const threshLine = tables.map(() => 0.75)

      return {
        x: tables,
        y: unionScores,
        baseline: threshLine,
        qualified: unionScores.filter((s) => s >= 0.75).length,
        diagnostic: 'Tables 1 and 2 are union-compatible; safe to append rows to expand training sample size',
      }
    } else {
      // Fanout risk across 5 join stages (Base N = 10k rows)
      // J1: 1-to-1 customer demographics (10k rows)
      // J2: 1-to-1 account metadata (10k rows)
      // J3: 1-to-N transaction history (10k * fanoutMultiplier)
      // J4: 1-to-N support tickets (10k * fanoutMultiplier * 1.5)
      // J5: 1-to-N web clicks (10k * fanoutMultiplier * 2.2)
      const stages = [1, 2, 3, 4, 5]
      const baseRow = 10
      const rowCounts = [
        baseRow,
        baseRow,
        baseRow * fanoutMultiplier,
        baseRow * fanoutMultiplier * 1.4,
        baseRow * fanoutMultiplier * 2.0,
      ]
      const originalLine = stages.map(() => baseRow)

      return {
        x: stages,
        y: rowCounts,
        baseline: originalLine,
        qualified: 0,
        diagnostic:
          fanoutMultiplier > 1.5
            ? `WARNING: Row multiplication risk (${(fanoutMultiplier * 2).toFixed(1)}x expansion). Generates duplicate entity keys across splits!`
            : 'Clean 1-to-1 join profile',
      }
    }
  }, [discoveryType, containmentCutoff, fanoutMultiplier])

  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'Threshold / Original Scale Reference',
              x: results.x,
              y: results.baseline,
              colour: t.tab2,
              width: 1.8,
              dash: 'dashed',
            },
          ]),
          points([
            {
              name: 'Evaluated Table Metrics',
              x: results.x,
              y: results.y,
              colour: discoveryType === 'fanout' && fanoutMultiplier > 1.5 ? t.tab1 : t.tab0,
              size: 8,
            },
          ]),
          ...(discoveryType === 'fanout'
            ? [lines([{ name: 'Expanded Row Count Path', x: results.x, y: results.y, colour: t.tab0, width: 2.2 }])]
            : []),
        ],
        {
          figure: fig,
          title: 'Discovery Metric Profile',
          x: {
            label:
              discoveryType === 'fanout'
                ? 'Join Augmentation Sequence (1: Base, 2: Meta, 3: Transactions, 4: Tickets, 5: Clicks)'
                : 'Candidate Data Lake Tables (T1 to T5)',
            limits: [0.5, 5.5],
          },
          y: {
            label:
              discoveryType === 'fanout'
                ? 'Resulting Table Row Count (Thousands)'
                : discoveryType === 'joinable'
                  ? 'Key Containment Score $C(Q, T)$'
                  : 'Schema Unionability Alignment Score',
            limits: discoveryType === 'fanout' ? [0, 110] : [0, 1.05],
          },
        },
      ),
    [discoveryType, fanoutMultiplier, results, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Dataset Discovery & Table Augmentation Explorer"
      caption="Three dataset-search tasks, chosen with the selector, over five candidate tables, from illustrative scores. Joinable search: the containment $C(Q, T)$ of the query's key values in each table (blue) against the chosen threshold (green, dashed); tables above it can be joined to enrich the query. Unionable search: how well each table's schema aligns with the query's (blue) against a threshold of 0.75 (green, dashed); tables above it can be appended as more rows. Fan-out: the row count of a base table of 10,000 rows as four tables are joined in turn (blue, orange once each key matches more than 1.5 rows), against the original count (green, dashed); a key that matches several rows multiplies the rows and copies one entity into several rows that can land on both sides of a split."
      controls={
        <>
          <Select
            label="discovery paradigm"
            value={state.discoveryType}
            options={DISCOVERY_TYPE_OPTIONS}
            onChange={(v) => set({ discoveryType: v })}
          />
          <NumberField
            label="containment threshold $C(Q, T)$"
            value={state.containmentCutoff}
            onChange={(v) => set({ containmentCutoff: v })}
            min={0.2}
            max={0.95}
            step={0.05}
          />
          <NumberField
            label="join fan-out multiplier (rows per key)"
            value={state.fanoutMultiplier}
            onChange={(v) => set({ fanoutMultiplier: v })}
            min={1.0}
            max={5.0}
            step={0.5}
          />
        </>
      }
      readouts={[
        { label: 'Discovery Status', value: results.diagnostic },
        ...(discoveryType === 'joinable'
          ? [
              {
                label: 'Qualified Join Tables',
                value: `${results.qualified} tables (C ≥ ${containmentCutoff.toFixed(2)})`,
              },
            ]
          : []),
        ...(discoveryType === 'unionable'
          ? [{ label: 'Union Candidates', value: 'Tables 1 & 2 share aligned entity schemas' }]
          : []),
        ...(discoveryType === 'fanout'
          ? [
              {
                label: (
                  <span className="inline-flex items-center gap-1.5">
                    <span
                      aria-hidden
                      className="size-2 shrink-0 rounded-full"
                      style={{ background: fanoutMultiplier > 1.5 ? t.tab7 : t.tab0 }}
                    />
                    Split Contamination Hazard
                  </span>
                ),
                value:
                  fanoutMultiplier > 1.5
                    ? 'CRITICAL: Must group-split by primary entity ID'
                    : 'Low risk of entity leakage',
              },
            ]
          : []),
      ]}
    >
      <ResponsiveChart aspect={2} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
