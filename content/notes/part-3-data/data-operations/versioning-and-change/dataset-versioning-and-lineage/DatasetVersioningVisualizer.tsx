import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, Select, useParams, useTokens } from 'omai-render/react'

type VersioningModel = 'content_hash' | 'time_travel' | 'mutable'

const VERSIONING_MODEL_OPTIONS: { value: VersioningModel; label: string }[] = [
  {
    value: 'time_travel',
    label: 'Transaction Log Time-Travel (Delta / Iceberg commit log: Polyzotis et al. 2018)',
  },
  { value: 'content_hash', label: 'Content-Addressable Hashes (SHA-256 Merkle DAG: Zaharia et al. 2018)' },
  { value: 'mutable', label: 'Unversioned Overwrites (Direct database updates: destroys auditability)' },
]

export function DatasetVersioningVisualizer() {
  const { values, set } = useParams({ versioningModel: 'time_travel' as VersioningModel, asOfDaysAgo: 30 })
  const { versioningModel, asOfDaysAgo } = values

  const results = useMemo(() => {
    // Generate cumulative storage footprint across snapshot commits C in [1, 10]
    const cGrid: number[] = []
    const storageFootprintGrid: number[] = []

    for (let c = 1; c <= 10; c += 1) {
      cGrid.push(c)
      let storage = 0
      if (versioningModel === 'mutable') {
        // Flat constant size, but historical versions permanently lost
        storage = 100.0
      } else if (versioningModel === 'time_travel') {
        // Copy-on-write / Parquet delta sharing: only changed row groups stored
        storage = 100.0 + (c - 1) * 8.5
      } else {
        // Content-hash deduplication: shared chunks deduplicated via SHA-256
        storage = 100.0 + (c - 1) * 12.0
      }
      storageFootprintGrid.push(storage)
    }

    const days = asOfDaysAgo
    let reproducibility = ''
    let lineageStatus = ''
    let storageOverhead = ''

    if (versioningModel === 'mutable') {
      reproducibility = '0% Reproducible (Historical state permanently overwritten)'
      lineageStatus = 'Broken Lineage: Unable to reproduce model trained on past data'
      storageOverhead = '1.0x (No history preserved)'
    } else if (versioningModel === 'time_travel') {
      reproducibility = '100% Bit-Exact Reproducibility'
      lineageStatus = `Valid As-Of Query: Restored snapshot from ${days} days ago via commit log`
      storageOverhead = '1.7x (Copy-on-write Parquet file sharing across 90 days)'
    } else {
      reproducibility = '100% Cryptographically Certified'
      lineageStatus = `Merkle DAG Verified: SHA-256 commit hash pinned to model artifact`
      storageOverhead = '1.9x (Chunk deduplication across dataset revisions)'
    }

    return {
      cGrid,
      storageFootprintGrid,
      currentCommit: Math.min(10, Math.max(1, Math.round(10 - days / 10))),
      reproducibility,
      lineageStatus,
      storageOverhead,
    }
  }, [versioningModel, asOfDaysAgo])

  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'storage footprint curve (GB)',
              x: results.cGrid,
              y: results.storageFootprintGrid,
              colour: versioningModel === 'mutable' ? t.tab1 : t.tab0,
              width: 2.5,
            },
          ]),
          points([
            {
              name: 'active snapshot commit point',
              x: [results.currentCommit],
              y: [results.storageFootprintGrid[results.currentCommit - 1]],
              colour: versioningModel === 'mutable' ? t.tab1 : t.tab0,
              size: 6,
            },
          ]),
        ],
        {
          figure: fig,
          title: 'Storage footprint growth across dataset revisions',
          x: { label: 'dataset revision commits over time', limits: [1, 10] },
          y: { label: 'cumulative storage footprint (GB)', limits: [80, 240] },
        },
      ),
    [results, versioningModel, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Dataset versioning, copy-on-write storage, and model lineage provenance"
      caption="Evaluating dataset versioning architectures for machine learning reproducibility (Polyzotis et al. 2018, Zaharia et al. 2018). In production, models must be auditably linked to the exact training data that produced them. Unversioned mutable databases overwrite records, permanently destroying reproducibility. Modern lakehouses (Delta Lake, Apache Iceberg) use append-only transaction logs to enable 'as-of' time-travel queries, preserving historical snapshots via copy-on-write file sharing without duplicating full terabyte datasets."
      controls={
        <>
          <Select
            label="dataset versioning architecture"
            value={versioningModel}
            options={VERSIONING_MODEL_OPTIONS}
            onChange={(v) => set({ versioningModel: v })}
          />
          <NumberField
            label="as-of time-travel query horizon (days in the past)"
            value={asOfDaysAgo}
            onChange={(v) => set({ asOfDaysAgo: v })}
            min={0}
            max={90}
            step={5}
            integer
          />
        </>
      }
      readouts={[
        { label: 'reproducibility guarantee', value: results.reproducibility },
        { label: 'lineage provenance state', value: results.lineageStatus },
        { label: 'storage efficiency', value: results.storageOverhead },
      ]}
    >
      <ResponsiveChart aspect={2} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
