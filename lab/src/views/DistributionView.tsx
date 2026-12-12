import { useCallback, useId, useMemo } from 'react'
import type { Distribution, MultivariateNormal } from 'omai-engine/dists'
import { keyFromPath, type Key } from 'omai-engine/random'
import { tests } from 'omai-engine/stats'
import { reshape, tensor, toFlat, type Tensor, type Value } from 'omai-engine/tensor'
import { cartesian, ecdfCurve, heatmap, histogram, lines, points, type Layer } from 'omai-render/charts'
import type { Figure, Range } from 'omai-render/figure'
import { Readouts, ResponsiveChart, useTokens, type ReadoutItem, useHeldRange } from 'omai-render/react'
import { slot } from '@lab/kit/plot/data'
import { distributionRange, isDiscrete } from './distribution-range'
import { formatValue } from './format'
import { registerKind, registerView } from './registry'

export type DistributionPanelProps = {
  /** A univariate distribution (a batch draws one curve per member, up to eight), or a bivariate one (event [2]). */
  distribution: Distribution
  /** The x range (univariate) or [lo, hi] for both axes (bivariate); default from the quantiles or the moments. */
  range?: [number, number]
  /** The y range of a bivariate view; default from the moments. */
  yRange?: [number, number]
  /** Draws shown against the density (default 2000; 0 for none). Only for an unbatched distribution. */
  samples?: number
  /** Seed of the key the draws come from (default 1). */
  seed?: number | string
  xLabel?: string
  yLabel?: string
  /**
   * Refit the axes as the distribution changes (default true). False, for parameter exploration: x holds `range` (pass
   * the range of the family's default parameters), the density's y axis grows to hold every curve seen, and the cdf
   * stays on [0, 1]; `axisKey` (e.g. the family) refits.
   */
  rescaleOnChange?: boolean
  axisKey?: string | number
}

/** The random key of the draws: a numeric seed, or a string path under seed 0. */
const drawKey = (seed: number | string): Key =>
  typeof seed === 'number' ? keyFromPath(seed, 'lab/distribution') : keyFromPath(0, 'lab/distribution', seed)

/** A derived quantity for a readout: '—' when the family has no closed form (the method throws). */
function attempt(f: () => Value | number): string {
  try {
    const v = f()
    return (typeof v === 'number' ? [v] : toFlat(v)).map(formatValue).join(', ')
  } catch {
    return '—'
  }
}

/** Non-finite values become gaps in lines. */
const gap = (v: number) => (Number.isFinite(v) ? v : Number.NaN)

/** Integer labels only on an integer axis. */
const integerTicks = (v: number) => (Number.isInteger(v) ? String(v) : '')

/**
 * A distribution object as one panel. Univariate: the density (or mass) with a histogram of draws under it, the cdf
 * against the empirical cdf of the draws (the two charts share a hover), and readouts of the moments, entropy, mode,
 * support, shapes and the Kolmogorov–Smirnov distance of the draws (omai-engine `tests.kstest`). A batch draws one curve
 * per member. Bivariate (event shape [2]): the density as a heatmap with draws over it, and the mean and covariance.
 * Quantities with no closed form show '—'.
 */
export function DistributionPanel(props: DistributionPanelProps) {
  const d = props.distribution
  if (d.eventShape.length === 1 && d.eventShape[0] === 2 && d.batchShape.length === 0)
    return <BivariatePanel {...props} />
  if (d.eventShape.length !== 0) {
    return (
      <div className="text-sm text-muted-foreground">
        DistributionPanel draws univariate and bivariate distributions; this one has event shape [
        {d.eventShape.join(', ')}].
      </div>
    )
  }
  return <UnivariatePanel {...props} />
}

/** The default title of a distribution's figure: its name and parameters. */
const titleOf = (d: Distribution) =>
  d.eventShape.length === 0 ? `${d.name} (${Object.keys(d.params).join(', ')})` : d.name

const isDistribution = (o: unknown): o is Distribution =>
  typeof o === 'object' &&
  o !== null &&
  typeof (o as Distribution).prob === 'function' &&
  typeof (o as Distribution).sample === 'function' &&
  Array.isArray((o as Distribution).eventShape)

registerKind('distribution', isDistribution)
registerView<Distribution>({
  key: 'distribution/density',
  kind: 'distribution',
  description:
    'The density or mass with a histogram of draws, the cdf against the empirical cdf, and the moments (univariate); the density as a heatmap with draws (bivariate).',
  title: titleOf,
  render: (d) => <DistributionPanel distribution={d} />,
})

function UnivariatePanel({
  distribution: d,
  range,
  samples = 2000,
  seed = 1,
  xLabel = 'x',
  rescaleOnChange = true,
  axisKey,
}: DistributionPanelProps) {
  const t = useTokens()
  const group = useId()
  const discrete = isDiscrete(d)
  const batch = d.batchShape
  const members = batch.reduce((a, b) => a * b, 1)
  const shown = Math.min(members, 8)
  const [lo, hi] = useMemo(() => range ?? distributionRange(d), [d, range])
  const xs = useMemo(() => {
    if (discrete) {
      const a = Math.ceil(lo)
      const b = Math.max(a, Math.min(Math.floor(hi), a + 400))
      return Array.from({ length: b - a + 1 }, (_, i) => a + i)
    }
    return Array.from({ length: 401 }, (_, i) => lo + ((hi - lo) * i) / 400)
  }, [discrete, lo, hi])
  // Evaluate on a grid shaped [n, 1, …, 1] so that it broadcasts against the batch: the result is [n, ...batch].
  const curves = useMemo(() => {
    const grid = reshape(tensor(xs), [xs.length, ...batch.map(() => 1)]) as Tensor
    const column = (v: Value) => {
      const flat = toFlat(v)
      return Array.from({ length: shown }, (_, m) =>
        xs.map((_, i) => gap(flat[i * members + m] ?? flat[i] ?? Number.NaN)),
      )
    }
    return { density: column(d.prob(grid)), cdf: column(d.cdf(grid)) }
  }, [d, xs, batch, members, shown])
  const draws = useMemo(() => {
    if (samples <= 0 || members !== 1) return null
    return toFlat(d.sample(drawKey(seed), [samples]))
  }, [d, samples, seed, members])
  const ks = useMemo(() => (draws && !discrete ? tests.kstest(draws, d).statistic : Number.NaN), [d, draws, discrete])
  const frequencies = useMemo(() => {
    if (!draws || !discrete) return null
    const counts = new Map<number, number>()
    for (const v of draws) counts.set(v, (counts.get(v) ?? 0) + 1)
    return xs.map((k) => (counts.get(k) ?? 0) / draws.length)
  }, [draws, discrete, xs])
  // The density axis: fitted to the curves (and the bars), or holding the union of every fit while parameters move.
  const top = useMemo(() => {
    let m = 0
    for (const c of curves.density) for (const v of c) if (Number.isFinite(v)) m = Math.max(m, v)
    for (const v of frequencies ?? []) m = Math.max(m, v)
    return m > 0 ? m * 1.08 : 1
  }, [curves.density, frequencies])
  const held = useHeldRange([0, top], String(axisKey ?? ''))
  const memberName = (m: number, own: string) => (shown > 1 ? `member ${m}` : own)
  const buildDensity = useCallback(
    (fig: Figure) => {
      const layers: Layer[] = []
      if (draws && discrete && frequencies)
        layers.push(
          histogram(xs, {
            bins: xs.flatMap((k) => [k - 0.4, k + 0.4]),
            weights: frequencies,
            name: 'draws (frequency)',
            colour: t.muted,
            opacity: 0.5,
          }),
        )
      else if (draws)
        layers.push(
          histogram(draws, {
            bins: 60,
            range: [lo, hi],
            density: true,
            name: 'draws (density)',
            colour: t.muted,
            opacity: 0.5,
          }),
        )
      if (discrete)
        layers.push(
          points(
            curves.density.map((y, m) => ({ name: memberName(m, 'mass'), x: xs, y, colour: slot(t, m), size: 7 })),
          ),
        )
      else
        layers.push(
          lines(
            curves.density.map((y, m) => ({ name: memberName(m, 'density'), x: xs, y, colour: slot(t, m), width: 2 })),
          ),
        )
      const yLimits: Range | { kind: 'auto'; includeZero: true } = rescaleOnChange
        ? { kind: 'auto', includeZero: true }
        : held
      return cartesian(layers, {
        figure: fig,
        x: { label: xLabel, limits: [lo, hi], ...(discrete ? { format: integerTicks } : {}) },
        y: { label: discrete ? 'probability' : 'density', limits: yLimits },
      })
    },
    // memberName depends only on `shown`.
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [draws, discrete, frequencies, xs, lo, hi, curves.density, shown, rescaleOnChange, held, xLabel, t],
  )
  const buildCdf = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(curves.cdf.map((y, m) => ({ name: memberName(m, 'cdf'), x: xs, y, colour: slot(t, m), width: 2 }))),
          ...(draws ? [ecdfCurve(draws, { name: 'empirical cdf', colour: slot(t, 1), dash: 'dashed' })] : []),
        ],
        {
          figure: fig,
          x: { label: xLabel, limits: [lo, hi], ...(discrete ? { format: integerTicks } : {}) },
          y: { label: 'cdf', limits: [0, 1] },
        },
      ),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [curves.cdf, draws, xs, lo, hi, discrete, shown, xLabel, t],
  )
  const support = d.support
  const supportText =
    'low' in support || 'high' in support
      ? `${support.kind} [${'low' in support ? attempt(() => support.low) : '−∞'}; ${'high' in support ? attempt(() => support.high) : '∞'}]`
      : support.kind
  const items: ReadoutItem[] = [
    { label: 'mean', value: attempt(() => d.mean()) },
    { label: 'variance', value: attempt(() => d.variance()) },
    { label: 'sd', value: attempt(() => d.stddev()) },
    { label: 'entropy (nats)', value: attempt(() => d.entropy()) },
    { label: 'mode', value: attempt(() => d.mode()) },
    { label: 'support', value: supportText },
    { label: 'batch × event', value: `[${batch.join(', ')}] × []` },
    ...(Number.isFinite(ks) && draws
      ? [
          {
            label: 'KS distance of draws',
            value: `${formatValue(ks)} (5% critical ${formatValue(1.36 / Math.sqrt(draws.length))})`,
          },
        ]
      : []),
  ]
  return (
    <div className="flex w-full flex-col gap-1">
      <ResponsiveChart group={group} aspect={720 / 200} narrowAspect={1.6} build={buildDensity} />
      <ResponsiveChart group={group} aspect={720 / 160} narrowAspect={2} build={buildCdf} />
      <Readouts items={items} />
    </div>
  )
}

function BivariatePanel({
  distribution: d,
  range,
  yRange,
  samples = 1000,
  seed = 1,
  xLabel = 'x₁',
  yLabel = 'x₂',
}: DistributionPanelProps) {
  const t = useTokens()
  const [xr, yr] = useMemo((): [[number, number], [number, number]] => {
    if (range && yRange) return [range, yRange]
    try {
      const m = toFlat(d.mean())
      const s = toFlat(d.stddev())
      const [m0, m1, s0, s1] = [m[0] ?? 0, m[1] ?? 0, s[0] ?? 1, s[1] ?? 1]
      return [range ?? [m0 - 3.5 * s0, m0 + 3.5 * s0], yRange ?? [m1 - 3.5 * s1, m1 + 3.5 * s1]]
    } catch {
      return [range ?? [0, 1], yRange ?? [0, 1]]
    }
  }, [d, range, yRange])
  const n = 81
  const { gx, gy, z } = useMemo(() => {
    const gx = Array.from({ length: n }, (_, i) => xr[0] + ((xr[1] - xr[0]) * i) / (n - 1))
    const gy = Array.from({ length: n }, (_, i) => yr[0] + ((yr[1] - yr[0]) * i) / (n - 1))
    const pts: number[][] = []
    for (const y of gy) for (const x of gx) pts.push([x, y])
    const p = toFlat(d.prob(tensor(pts)))
    // Row i is y = gy[i] (heatmap row 0 at the bottom).
    const z = gy.map((_, i) => gx.map((_, j) => gap(p[i * n + j] ?? Number.NaN)))
    return { gx, gy, z }
  }, [d, xr, yr])
  const draws = useMemo(() => {
    if (samples <= 0) return null
    const flat = toFlat(d.sample(drawKey(seed), [samples]))
    // Only the draws inside the grid, so the axes end at the density's edges.
    const x: number[] = []
    const y: number[] = []
    for (let i = 0; i + 1 < flat.length; i += 2) {
      const [a, b] = [flat[i] ?? Number.NaN, flat[i + 1] ?? Number.NaN]
      if (a < xr[0] || a > xr[1] || b < yr[0] || b > yr[1]) continue
      x.push(a)
      y.push(b)
    }
    return { x, y }
  }, [d, samples, seed, xr, yr])
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          heatmap(z, { x: gx, y: gy, smooth: 'cells', label: 'density' }),
          ...(draws && draws.x.length
            ? [points([{ name: 'draws', x: draws.x, y: draws.y, colour: slot(t, 1), size: 3, opacity: 0.7 }])]
            : []),
        ],
        { figure: fig, x: { label: xLabel, limits: xr }, y: { label: yLabel, limits: yr }, aspect: 'equal' },
      ),
    [z, gx, gy, draws, xLabel, yLabel, xr, yr, t],
  )
  const covariance = (d as Partial<MultivariateNormal>).covariance
  const items: ReadoutItem[] = [
    { label: 'mean', value: attempt(() => d.mean()) },
    { label: 'covariance', value: covariance ? attempt(() => covariance.call(d)) : '—' },
    { label: 'entropy (nats)', value: attempt(() => d.entropy()) },
    { label: 'batch × event', value: `[${d.batchShape.join(', ')}] × [${d.eventShape.join(', ')}]` },
  ]
  return (
    <div className="flex w-full flex-col gap-2">
      <ResponsiveChart aspect={1.2} narrowAspect={1} build={build} />
      <Readouts items={items} />
    </div>
  )
}
