import { useCallback, useMemo } from 'react'
import { histogram as countBins, mean, quantile, tests, variance } from 'omai-engine/stats'
import { linspace, toFlat } from 'omai-engine/tensor'
import { cartesian, histogram, lines, points, type Layer } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { Readouts, ResponsiveChart, useTokens, type ReadoutItem } from 'omai-render/react'
import { slot } from '@lab/kit/plot/data'
import { formatValue } from './format'
import { histogramBars } from './histogram'

/** Reference moments shown beside the sample's own. */
export type ReferenceMoments = { mean?: number; variance?: number }

export type SamplesPanelProps =
  | {
      /** Continuous draws, drawn as a density histogram. */
      kind?: 'histogram'
      samples: ArrayLike<number>
      /** The reference density, drawn as a line over the histogram. */
      density?: (x: number) => number
      /** The reference cdf; when given, the Kolmogorov–Smirnov distance is shown. */
      cdf?: (x: number) => number
      /** Histogram range; default the 0.5% to 99.5% sample quantiles (heavy tails would flatten the plot). */
      range?: [number, number]
      bins?: number
      reference?: ReferenceMoments
      xLabel?: string
    }
  | {
      /** Integer draws, drawn as relative frequencies against a reference mass function. */
      kind: 'discrete'
      samples: ArrayLike<number>
      pmf?: (k: number) => number
      reference?: ReferenceMoments
      xLabel?: string
    }
  | {
      /** Two-dimensional draws, drawn as a scatter, with optional reference marks (e.g. a covariance ellipse). */
      kind: 'scatter'
      x: ArrayLike<number>
      y: ArrayLike<number>
      /** Reference layers drawn over the draws (e.g. a covariance ellipse as a `lines` layer). */
      layers?: readonly Layer[]
      xRange?: [number, number]
      yRange?: [number, number]
      xLabel?: string
      yLabel?: string
      /** Most points drawn; further draws are counted but not drawn. Default 4000. */
      maxPoints?: number
    }

/** Non-finite values (e.g. a density's pole at an end of its support) become gaps in the line. */
const finiteOrGap = (v: number) => (Number.isFinite(v) ? v : Number.NaN)

const withExact = (value: number, exact: number | undefined) =>
  `${formatValue(value)}${exact !== undefined ? ` (exact ${formatValue(exact)})` : ''}`

/** n, the sample mean and the unbiased sample variance (omai-engine stats), against the exact moments when known. */
function momentItems(samples: ArrayLike<number>, reference?: ReferenceMoments): ReadoutItem[] {
  const x = Array.from(samples)
  return [
    { label: 'n', value: String(x.length) },
    { label: 'mean', value: withExact(mean(x), reference?.mean) },
    { label: 'variance', value: withExact(variance(x, { ddof: 1 }), reference?.variance) },
  ]
}

/** Integer labels only on an integer axis. */
const integerTicks = (v: number) => (Number.isInteger(v) ? String(v) : '')

/**
 * Draws from a sampler against the distribution they should follow, as one panel: a density histogram under the
 * reference density, a relative-frequency plot against a mass function, or a scatter for pairs. Readouts under the
 * chart give the sample moments against the exact ones and, when a cdf is given, the Kolmogorov–Smirnov distance with
 * its p-value (`tests.kstest` from omai-engine/stats).
 */
export function SamplesPanel(props: SamplesPanelProps) {
  if (props.kind === 'discrete') return <DiscreteSamples {...props} />
  if (props.kind === 'scatter') return <ScatterSamples {...props} />
  return <HistogramSamples {...props} />
}

function HistogramSamples({
  samples,
  density,
  cdf,
  range,
  bins = 60,
  reference,
  xLabel = 'x',
}: Extract<SamplesPanelProps, { samples: ArrayLike<number> }> & { kind?: 'histogram' }) {
  const t = useTokens()
  const [lo0, hi0] = range ?? []
  const { bars, line, ks } = useMemo(() => {
    const draws = Array.from(samples)
    const [lo, hi] = [lo0 ?? quantile(draws, 0.005), hi0 ?? quantile(draws, 0.995)]
    const b = histogramBars(countBins(draws, { bins, range: [lo, hi] }))
    // Density over all n draws, so the bars integrate to the share that falls in the range.
    const inRange = b.counts.reduce((a, c) => a + c, 0)
    const scale = draws.length > 0 ? inRange / draws.length : 1
    const xs = density ? toFlat(linspace(lo, hi, 301)) : null
    const ks = cdf && draws.length > 0 ? tests.kstest(draws, cdf) : null
    return {
      bars: { x: b.x, edges: b.edges, y: b.density.map((d) => d * scale) },
      line: xs && density ? { x: xs, y: xs.map((x) => finiteOrGap(density(x))) } : null,
      ks,
    }
  }, [samples, density, cdf, lo0, hi0, bins])
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          histogram(bars.x, { bins: bars.edges, weights: bars.y, name: 'samples', colour: slot(t, 0), opacity: 0.6 }),
          ...(line ? [lines([{ name: 'density', x: line.x, y: line.y, colour: slot(t, 1), width: 2 }])] : []),
        ],
        { figure: fig, x: { label: xLabel }, y: { label: 'density' } },
      ),
    [bars, line, xLabel, t],
  )
  const items: ReadoutItem[] = [
    ...momentItems(samples, reference),
    ...(cdf
      ? [
          {
            label: 'KS distance',
            value: ks ? `${formatValue(ks.statistic)} (p = ${formatValue(ks.pValue)})` : '–',
          },
        ]
      : []),
  ]
  return (
    <div className="flex w-full flex-col gap-2">
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.3} build={build} />
      <Readouts items={items} />
    </div>
  )
}

function DiscreteSamples({ samples, pmf, reference, xLabel = 'k' }: Extract<SamplesPanelProps, { kind: 'discrete' }>) {
  const t = useTokens()
  const { ks, freq } = useMemo(() => {
    const draws = Array.from(samples)
    if (draws.length === 0) return { ks: [] as number[], freq: [] as number[] }
    const lo = Math.min(...draws)
    const hi = Math.max(...draws)
    // One bin per integer: edges at the half-integers.
    const h = countBins(draws, { bins: toFlat(linspace(lo - 0.5, hi + 0.5, hi - lo + 2)) })
    const ks = Array.from({ length: hi - lo + 1 }, (_, i) => lo + i)
    return { ks, freq: toFlat(h.counts).map((c) => c / draws.length) }
  }, [samples])
  const mass = useMemo(() => (pmf ? ks.map(pmf) : null), [ks, pmf])
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          // Integer bars: a bin of width 0.8 around each k, the gaps between them empty.
          ...(ks.length
            ? [
                histogram(ks, {
                  bins: ks.flatMap((k) => [k - 0.4, k + 0.4]),
                  weights: ks.flatMap((_, i) => [freq[i] ?? 0]),
                  name: 'samples',
                  colour: slot(t, 0),
                  opacity: 0.6,
                }),
              ]
            : []),
          ...(mass && ks.length ? [points([{ name: 'pmf', x: ks, y: mass, colour: slot(t, 1), size: 8 }])] : []),
        ],
        {
          figure: fig,
          x: { label: xLabel, format: integerTicks },
          y: { label: 'probability', limits: { kind: 'auto', includeZero: true } },
        },
      ),
    [ks, freq, mass, xLabel, t],
  )
  return (
    <div className="flex w-full flex-col gap-2">
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.3} build={build} />
      <Readouts items={momentItems(samples, reference)} />
    </div>
  )
}

function ScatterSamples({
  x,
  y,
  layers,
  xRange,
  yRange,
  xLabel = 'x',
  yLabel = 'y',
  maxPoints = 4000,
}: Extract<SamplesPanelProps, { kind: 'scatter' }>) {
  const t = useTokens()
  const drawn = useMemo(() => {
    const n = Math.min(x.length, maxPoints)
    return {
      x: Array.from({ length: n }, (_, i) => x[i] ?? Number.NaN),
      y: Array.from({ length: n }, (_, i) => y[i] ?? Number.NaN),
    }
  }, [x, y, maxPoints])
  const equal = xRange !== undefined && yRange !== undefined
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([{ name: 'samples', x: drawn.x, y: drawn.y, colour: slot(t, 0), size: 4, opacity: 0.6 }]),
          ...(layers ?? []),
        ],
        {
          figure: fig,
          x: { label: xLabel, ...(xRange ? { limits: xRange } : {}) },
          y: { label: yLabel, ...(yRange ? { limits: yRange } : {}) },
          ...(equal ? { aspect: 'equal' as const } : {}),
        },
      ),
    [drawn, layers, xLabel, yLabel, xRange, yRange, equal, t],
  )
  const items: ReadoutItem[] = [
    { label: 'n', value: String(x.length) },
    ...(x.length > maxPoints ? [{ label: 'drawn', value: String(maxPoints) }] : []),
  ]
  return (
    <div className="flex w-full flex-col gap-2">
      <ResponsiveChart aspect={equal ? 1 : 720 / 280} narrowAspect={1} build={build} />
      <Readouts items={items} />
    </div>
  )
}
