import { useCallback, useMemo } from 'react'
import { cartesian, columns, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, ResponsiveChart, Select, useParams, useTokens } from 'omai-render/react'
import { Generator, keyFromPath } from 'omai-engine/random'
import { toFlat } from 'omai-engine/tensor'

/** Rows in the column, and the histogram bin width. */
const N = 1000
const BIN = 2

type DistributionPatternOption = 'bimodal_empty_center' | 'sentinel_pollution'

const DISTRIBUTION_PATTERN_OPTIONS: { value: DistributionPatternOption; label: string }[] = [
  { value: 'bimodal_empty_center', label: 'Bimodal mixture (mean near 50, but no mass there)' },
  { value: 'sentinel_pollution', label: 'Sentinel pollution (missing values coded as 0)' },
]

type InspectionLensOption = 'naive_head' | 'random_sample' | 'extrema_inspection'

const INSPECTION_LENS_OPTIONS: { value: InspectionLensOption; label: string }[] = [
  { value: 'naive_head', label: 'df.head(5) (the first 5 rows in file order)' },
  { value: 'random_sample', label: 'Random sample of 5 rows' },
  { value: 'extrema_inspection', label: 'Extremes and centre (2 smallest, 2 largest, the row nearest the mean)' },
]

export function ReadingRawExamplesVisualizer() {
  const { values, set } = useParams({
    distributionPattern: 'bimodal_empty_center' as DistributionPatternOption,
    inspectionLens: 'extrema_inspection' as InspectionLensOption,
  })

  const data = useMemo(() => {
    // The column, in file order. Bimodal: two sources of 500 rows each, N(25, 6) then N(75, 6), appended one after the
    // other. Sentinel: 950 rows from N(52, 12), then 50 rows written after a logging change that codes missing as 0.
    const g = new Generator(keyFromPath(21, values.distributionPattern === 'bimodal_empty_center' ? 0 : 1))
    const z = Array.from(toFlat(g.normal([N], 0, 1)))
    const rows =
      values.distributionPattern === 'bimodal_empty_center'
        ? z.map((v, i) => (i < N / 2 ? 25 : 75) + 6 * v)
        : z.map((v, i) => (i < 0.95 * N ? 52 + 12 * v : 0))
    const clipped = rows.map((v) => Math.max(0, Math.min(99.99, v)))
    const mean = rows.reduce((a, v) => a + v, 0) / N
    const std = Math.sqrt(rows.reduce((a, v) => a + (v - mean) ** 2, 0) / (N - 1))

    // Histogram as a density (fraction of rows per unit), and the normal density the mean and std alone suggest
    const counts = new Array(100 / BIN).fill(0)
    for (const v of clipped) counts[Math.floor(v / BIN)]++
    const binX = counts.map((_, i) => (i + 0.5) * BIN)
    const binH = counts.map((c) => c / (N * BIN))
    const gridX = Array.from({ length: 101 }, (_, i) => i)
    const normalY = gridX.map((x) => Math.exp(-0.5 * ((x - mean) / std) ** 2) / (std * Math.sqrt(2 * Math.PI)))

    return { rows, clipped, mean, std, binX, binH, gridX, normalY, pick: g.integers(0, N, [5]) }
  }, [values.distributionPattern])

  const results = useMemo(() => {
    const { rows, clipped, mean, binH } = data
    let shown: number[]
    if (values.inspectionLens === 'naive_head') {
      shown = [0, 1, 2, 3, 4]
    } else if (values.inspectionLens === 'random_sample') {
      shown = Array.from(toFlat(data.pick)).map(Number)
    } else {
      const order = rows.map((_, i) => i).sort((a, b) => rows[a] - rows[b])
      const nearest = order.reduce((best, i) => (Math.abs(rows[i] - mean) < Math.abs(rows[best] - mean) ? i : best))
      shown = [order[0], order[1], nearest, order[N - 2], order[N - 1]]
    }
    const values_ = shown.map((i) => rows[i])
    let finding: string
    if (values.distributionPattern === 'bimodal_empty_center') {
      const clusters = new Set(values_.map((v) => (v < 50 ? 'low' : 'high'))).size
      const gap = Math.min(...values_.map((v) => Math.abs(v - mean)))
      finding = `${clusters} of 2 clusters seen; the closest row shown is ${gap.toFixed(1)} from the mean`
    } else {
      const zeros = values_.filter((v) => v === 0).length
      finding = zeros > 0 ? `${zeros} sentinel zeros among the rows shown` : 'no sentinel zeros among the rows shown'
    }
    return {
      x: shown.map((i) => clipped[i]),
      y: shown.map((i) => binH[Math.floor(clipped[i] / BIN)]),
      listed: values_.map((v) => v.toFixed(1)).join(', '),
      finding,
    }
  }, [data, values.inspectionLens, values.distributionPattern])

  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          columns([{ name: 'rows in the column', x: data.binX, height: data.binH, width: BIN, colour: t.tab0 }]),
          lines([
            {
              name: 'normal with the same mean and std',
              x: data.gridX,
              y: data.normalY,
              colour: t.tab2,
              width: 2,
              dash: 'dashed',
            },
          ]),
          points([{ name: 'rows inspected', x: results.x, y: results.y, colour: t.fg, symbol: 'diamond', size: 10 }]),
        ],
        {
          figure: fig,
          title: 'The column against the rows an inspection shows',
          x: { label: 'feature value $x$', limits: [0, 100] },
          y: { label: 'density (fraction of rows per unit)', limits: [0, 1.1 * Math.max(...data.binH)] },
        },
      ),
    [data, results, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="What Aggregates Conceal: Diagnosing Pathologies by Reading Raw Examples"
      caption="A column of 1000 rows (blue histogram) with one of two pathologies, chosen with the selector, against the normal density that its mean and standard deviation alone suggest (green, dashed). Bimodal: two sources, centred at 25 and 75, appended one after the other, so the mean of about 50 falls where there are almost no rows. Sentinel: 5% of the rows, written after a logging change, code a missing value as 0; the mean and standard deviation stay plausible. The ink diamonds are the rows the chosen inspection shows: the head of the file shows only the first source and none of the sentinels, a random sample of five usually misses the sentinels, and the extremes with the row nearest the mean expose both pathologies."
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
        { label: 'mean', value: data.mean.toFixed(1) },
        { label: 'standard deviation', value: data.std.toFixed(1) },
        { label: 'rows shown', value: results.listed },
        { label: 'finding', value: results.finding },
      ]}
    >
      <ResponsiveChart aspect={2} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
