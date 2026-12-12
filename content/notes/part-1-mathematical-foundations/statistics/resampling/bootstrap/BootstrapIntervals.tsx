import { useCallback, useMemo, useState } from 'react'
import { cartesian, histogram, lines } from 'omai-render/charts'
import { extentOf, type Figure, niceRange, padRange, type Range, unionRange } from 'omai-render/figure'
import { Choice, FigureFrame, NumberField, ResponsiveChart, SeedInput, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Generator, keyFromPath } from 'omai-engine/random'
import { ndtri } from 'omai-engine/numerics/special'
import { bootstrap, median } from 'omai-engine/stats'
import { item, mean as meanOf, toFlat } from 'omai-engine/tensor'

type Stat = 'mean' | 'median'

const STATS: { value: Stat; label: string }[] = [
  { value: 'mean', label: 'mean' },
  { value: 'median', label: 'median' },
]

const BINS = 40
const ALPHA = 0.05

const mean = (xs: number[]) => item(meanOf(xs))

/** An axis range that grows to cover each new fit of the data and never shrinks, so the axis holds still. */
function useHeldRange(fit: Range): Range {
  const [held, setHeld] = useState<Range>(fit)
  const next = unionRange([held, fit]) ?? fit
  if (next[0] !== held[0] || next[1] !== held[1]) setHeld(next)
  return next
}

/**
 * Nonparametric bootstrap of the mean or median of a skewed (log-normal) sample. Draws B resamples with replacement,
 * then forms the percentile, basic and BCa 95% intervals from the same replicates.
 */
export function BootstrapIntervals() {
  const tokens = useTokens()
  const { values, set } = useParams({ stat: 'median' as Stat, n: 20, B: 2000, seed: 1 })

  const { n, B, stat, seed } = values
  const r = useMemo(() => {
    const f = stat === 'mean' ? mean : median
    const g = new Generator(keyFromPath(0, seed))
    const x = Array.from({ length: n }, () => Math.exp(item(g.normal([]))))
    // One key for the three intervals, so each is formed from the same B resamples.
    const boot = (method: 'percentile' | 'basic' | 'bca') =>
      bootstrap([x], (s) => f(Array.from(s)), {
        method,
        nResamples: B,
        level: 1 - ALPHA,
        key: keyFromPath(0, seed, 'resamples'),
      })
    const [percentile, basicResult, bcaResult] = [boot('percentile'), boot('basic'), boot('bca')]
    const theta = percentile.estimate.value
    const reps = toFlat(percentile.distribution)
    const sorted = [...reps].sort((a, b) => a - b)
    const se = percentile.estimate.standardError ?? NaN
    const interval = (e: { estimate: { interval?: readonly [number, number] } }): [number, number] => [
      e.estimate.interval?.[0] ?? NaN,
      e.estimate.interval?.[1] ?? NaN,
    ]
    const pct = interval(percentile)
    const basic = interval(basicResult)
    const bca = interval(bcaResult)
    // The BCa constants for the readout: bias correction z0 from the fraction of replicates below θ̂, acceleration a
    // from the jackknife.
    const below = reps.filter((t) => t < theta).length + 0.5 * reps.filter((t) => t === theta).length
    const z0 = item(ndtri(Math.min(Math.max(below / B, 1 / B), 1 - 1 / B)))
    const jack = x.map((_, i) => f(x.filter((__, j) => j !== i)))
    const jm = mean(jack)
    const num = jack.reduce((a, t) => a + (jm - t) ** 3, 0)
    const den = jack.reduce((a, t) => a + (jm - t) ** 2, 0)
    const acc = den > 0 ? num / (6 * den ** 1.5) : 0
    const m = theta + percentile.bias

    // The histogram's bins span the replicates (one unit wide when they all coincide).
    const lo = sorted[0]
    const hi = sorted[B - 1] > lo ? sorted[B - 1] : lo + BINS
    const width = (hi - lo) / BINS
    const counts = new Array<number>(BINS).fill(0)
    for (const t of reps) counts[Math.min(BINS - 1, Math.floor((t - lo) / width))]++
    const top = Math.max(...counts) / (B * width)
    const level = (k: number) => top * (1.08 + 0.08 * k)
    // An interval as a horizontal bar with end ticks, at height level(k); NaN breaks the line between the pieces.
    const bar = ([a, b]: [number, number], k: number) => ({
      x: [a, a, NaN, a, b, NaN, b, b],
      y: [
        level(k) - 0.03 * top,
        level(k) + 0.03 * top,
        NaN,
        level(k),
        level(k),
        NaN,
        level(k) - 0.03 * top,
        level(k) + 0.03 * top,
      ],
    })
    return {
      theta,
      se,
      pct,
      basic,
      bca,
      z0,
      acc,
      reps,
      lo,
      hi,
      bars: [bar(pct, 0), bar(basic, 1), bar(bca, 2)],
      thetaLine: { x: [theta, theta], y: [0, level(3)] },
      top: level(3) * 1.04,
      bias: m - theta,
    }
  }, [n, B, stat, seed])

  const xRange = useHeldRange(
    niceRange(padRange(extentOf([r.lo, r.hi, ...r.pct, ...r.basic, ...r.bca, r.theta]) ?? [0, 1], 0.04)),
  )
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          histogram(r.reps, {
            bins: BINS,
            range: [r.lo, r.hi],
            density: true,
            name: 'bootstrap replicates',
            colour: tokens.tab0,
          }),
          lines([
            { name: 'estimate θ̂', ...r.thetaLine, colour: tokens.fg, dash: 'dashed' },
            { name: 'percentile', ...r.bars[0], colour: tokens.tab1 },
            { name: 'basic', ...r.bars[1], colour: tokens.tab2 },
            { name: 'BCa', ...r.bars[2], colour: tokens.tab3 },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'value of the statistic', limits: xRange },
          y: { label: 'density', limits: [0, r.top] },
        },
      ),
    [r, xRange, tokens],
  )

  const fmt = ([a, b]: [number, number]) => `[${formatNumber(a)}, ${formatNumber(b)}]`
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The bootstrap distribution and three intervals"
      caption="A sample of size n from a right-skewed log-normal distribution (true median 1, true mean 1.65) is resampled B times with replacement. The histogram is the bootstrap distribution of the statistic; the three bars above it are 95% intervals built from the same replicates. The percentile and BCa intervals follow the skew of the bootstrap distribution; the basic interval reflects it about θ̂. For the median of a small sample the histogram is spiky, because a resampled median can only take a few of the observed values."
      controls={
        <>
          <Choice label="statistic" value={stat} options={STATS} onChange={(v) => set({ stat: v })} width="auto" />
          <NumberField
            label="sample size n"
            value={n}
            onChange={(v) => set({ n: v })}
            min={5}
            max={100}
            step={1}
            integer
          />
          <NumberField
            label="resamples B"
            value={B}
            onChange={(v) => set({ B: v })}
            min={100}
            max={5000}
            step={100}
            integer
          />
          <SeedInput value={seed} onChange={(v) => set({ seed: v })} />
        </>
      }
      readouts={[
        { label: 'θ̂', value: formatNumber(r.theta) },
        { label: 'bootstrap SE', value: formatNumber(r.se) },
        { label: 'bias estimate', value: formatNumber(r.bias) },
        { label: 'percentile', value: fmt(r.pct) },
        { label: 'basic', value: fmt(r.basic) },
        { label: 'BCa', value: fmt(r.bca) },
        { label: 'z₀, a', value: `${formatNumber(r.z0)}, ${formatNumber(r.acc)}` },
      ]}
    >
      <ResponsiveChart aspect={720 / 320} narrowAspect={1.3} build={build} />
    </FigureFrame>
  )
}
