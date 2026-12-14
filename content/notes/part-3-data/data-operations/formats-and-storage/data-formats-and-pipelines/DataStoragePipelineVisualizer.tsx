import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'

type StorageFormat = 'row' | 'columnar' | 'array' | 'sharded'

const STORAGE_FORMAT_OPTIONS: { value: StorageFormat; label: string }[] = [
  { value: 'sharded', label: 'Sharded Sequential Records (WebDataset / TFRecord: Linear streaming)' },
  { value: 'columnar', label: 'Columnar File (Apache Parquet: Projection pushdown, compressed chunks)' },
  { value: 'array', label: 'Chunked N-D Array (Zarr / HDF5: Multidimensional tensor slices)' },
  { value: 'row', label: 'Row Text Records (JSON Lines / CSV: Heavy text parsing overhead)' },
]

export function DataStoragePipelineVisualizer() {
  const { values, set } = useParams({ storageFormat: 'sharded' as StorageFormat, ioWorkers: 4 })
  const { storageFormat, ioWorkers } = values

  const results = useMemo(() => {
    // Generate throughput curves across workers W in [1, 16]
    const wGrid: number[] = []
    const throughputGrid: number[] = []
    const gpuStallGrid: number[] = []

    // GPU consumption bandwidth requirement: e.g. 1200 MB/s to saturate compute
    const gpuRequirement = 1200.0

    for (let w = 1; w <= 16; w += 1) {
      wGrid.push(w)
      let baseThroughputPerWorker = 0

      if (storageFormat === 'sharded') {
        // High sequential streaming bandwidth, minimal random IOPS
        baseThroughputPerWorker = 180.0
      } else if (storageFormat === 'columnar') {
        // Efficient decompression, moderate decode overhead
        baseThroughputPerWorker = 120.0
      } else if (storageFormat === 'array') {
        // Direct buffer memcpy, good chunk alignment
        baseThroughputPerWorker = 140.0
      } else {
        // Severe text parsing & string allocation bottleneck (Python GIL / JSON decode)
        baseThroughputPerWorker = 28.0
      }

      // Diminishing returns from disk/network bus saturation and IPC overhead
      const totalThroughput = (baseThroughputPerWorker * w) / (1.0 + 0.04 * (w - 1))
      throughputGrid.push(totalThroughput)

      const stallPct = Math.max(0, 100.0 * (1.0 - totalThroughput / gpuRequirement))
      gpuStallGrid.push(stallPct)
    }

    const currentW = ioWorkers
    const currentIdx = currentW - 1
    const currentThroughput = throughputGrid[currentIdx]
    const currentGpuStall = gpuStallGrid[currentIdx]

    let compressionRatio = '1.0x (Baseline)'
    let accessPattern = 'Sequential streaming'

    if (storageFormat === 'sharded') {
      compressionRatio = '2.8x (Tar / Zstandard sharded)'
      accessPattern = 'High-throughput sequential linear streaming'
    } else if (storageFormat === 'columnar') {
      compressionRatio = '4.2x (Parquet Snappy / Dictionary encoding)'
      accessPattern = 'Selective column projection pushdown'
    } else if (storageFormat === 'array') {
      compressionRatio = '2.1x (Blosc / Zstandard chunked arrays)'
      accessPattern = 'Multidimensional chunk strided slices'
    } else {
      compressionRatio = '1.2x (Gzip JSONL line streams)'
      accessPattern = 'Full record deserialization on every row'
    }

    return {
      wGrid,
      throughputGrid,
      gpuStallGrid,
      currentW,
      currentThroughput,
      currentGpuStall,
      compressionRatio,
      accessPattern,
    }
  }, [storageFormat, ioWorkers])

  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'pipeline throughput (MB/s)',
              x: results.wGrid,
              y: results.throughputGrid,
              colour: t.tab0,
              width: 2.5,
            },
          ]),
          points([
            {
              name: 'current worker configuration',
              x: [results.currentW],
              y: [results.currentThroughput],
              colour: t.tab0,
              size: 6,
            },
          ]),
        ],
        {
          figure: fig,
          title: 'Ingest throughput across parallel loader workers',
          x: { label: 'concurrent I/O prefetch workers', limits: [1, 16] },
          y: { label: 'pipeline ingest throughput (MB/s)', limits: [0, 2200] },
        },
      ),
    [results, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Storage format layout and data pipeline throughput dynamics"
      caption="Ingest throughput against the number of prefetch workers for the chosen storage format (blue), from illustrative per-worker rates of 180 MB/s for sharded sequential records, 140 for chunked arrays, 120 for columnar files and 28 for text records, less a coordination cost of 4% per extra worker; the marker shows the chosen number of workers. Sharded records stream fastest and meet an accelerator demand of 1,200 MB/s with 9 workers. Text records, which must be parsed row by row, reach only 280 MB/s with 16 workers, and the readouts show the accelerator idle most of the time."
      controls={
        <>
          <Select
            label="data storage format"
            value={storageFormat}
            options={STORAGE_FORMAT_OPTIONS}
            onChange={(v) => set({ storageFormat: v })}
          />
          <NumberField
            label="asynchronous I/O prefetch worker processes"
            value={ioWorkers}
            onChange={(v) => set({ ioWorkers: v })}
            min={1}
            max={16}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'ingest throughput', value: `${results.currentThroughput.toFixed(0)} MB/s` },
        { label: 'GPU data stall fraction', value: `${results.currentGpuStall.toFixed(1)}% idle waiting for I/O` },
        { label: 'compression efficiency', value: results.compressionRatio },
        { label: 'optimal access pattern', value: results.accessPattern },
      ]}
    >
      <ResponsiveChart aspect={2} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
