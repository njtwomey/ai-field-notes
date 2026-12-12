import { useCallback, useMemo, useState } from 'react'
import { cartesian, histogram, lines } from 'omai-render/charts'
import { type Figure, niceRange, type Range, unionRange } from 'omai-render/figure'
import { Choice, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Generator, keyFromPath } from 'omai-engine/random'
import { normalPdf } from 'omai-engine/numerics/special'
import { item, linspace, toFlat } from 'omai-engine/tensor'

type Source = 'normal' | 'exponential' | 'uniform'

const REPEATS = 3000
const BINS = 40

/** Each population has mean 1 and standard deviation 1, so only the shape differs. */
const draw: Record<Source, (r: Generator) => number> = {
  normal: (r) => 1 + item(r.normal([])),
  exponential: (r) => -Math.log(1 - item(r.uniform([]))),
  uniform: (r) => 1 + Math.sqrt(3) * (2 * item(r.uniform([])) - 1),
}

const SOURCES: { value: Source; label: string }[] = [
  { value: 'normal', label: 'normal' },
  { value: 'exponential', label: 'exponential' },
  { value: 'uniform', label: 'uniform' },
]

/** An axis range that grows to cover each new fit of the data and never shrinks, so the axis holds still. */
function useHeldRange(fit: Range): Range {
  const [held, setHeld] = useState<Range>(fit)
  const next = unionRange([held, fit]) ?? fit
  if (next[0] !== held[0] || next[1] !== held[1]) setHeld(next)
  return next
}

/** The sample mean of n draws, repeated many times, against the normal curve with standard deviation σ/√n. */
export function SamplingDistribution() {
  const tk = useTokens()
  const { values: state, set } = useParams({ n: 10, source: 'exponential' as Source, seed: 1 })

  const { seed, n, source } = state
  const result = useMemo(() => {
    const r = new Generator(keyFromPath(0, seed))
    const means = Array.from({ length: REPEATS }, () => {
      let total = 0
      for (let i = 0; i < n; i++) total += draw[source](r)
      return total / n
    })
    const se = 1 / Math.sqrt(n)
    const lo = 1 - 4.5 * se
    const hi = 1 + 4.5 * se
    const width = (hi - lo) / BINS
    const grand = means.reduce((a, b) => a + b, 0) / REPEATS
    const spread = Math.sqrt(means.reduce((a, b) => a + (b - grand) ** 2, 0) / (REPEATS - 1))
    const xs = toFlat(linspace(lo, hi, 200))
    const normalCurve = xs.map((x) => item(normalPdf((x - 1) / se)) / se)
    const layers = [
      // Scaled by all the means, so those outside the range still count in the total.
      histogram(means, {
        bins: BINS,
        range: [lo, hi],
        weights: means.map(() => 1 / (REPEATS * width)),
        name: 'sample means',
        colour: tk.tab0,
      }),
      lines([{ name: 'N(μ, σ²/n)', x: xs, y: normalCurve, colour: tk.tab1 }]),
    ]
    const tallest = Math.max(...normalCurve, (layers[0].extent.y ?? [0, 0])[1])
    return { layers, spread, se, lo, hi, tallest }
  }, [n, source, seed, tk])

  const xRange = useHeldRange(niceRange([result.lo, result.hi]))
  const yRange = useHeldRange(niceRange([0, result.tallest * 1.04]))
  const build = useCallback(
    (fig: Figure) =>
      cartesian(result.layers, {
        figure: fig,
        x: { label: 'sample mean', limits: xRange },
        y: { label: 'density', limits: yRange },
      }),
    [result, xRange, yRange],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The spread of the sample mean"
      caption="Each bar counts sample means from 3,000 independent samples of size n. The population has mean 1 and standard deviation 1 in every case. The means spread with standard deviation 1/√n, the standard error, whatever the population's shape. For a skewed population the histogram is skewed at small n and becomes normal as n grows."
      controls={
        <>
          <NumberField
            label="sample size n"
            value={n}
            onChange={(v) => set({ n: v })}
            min={1}
            max={100}
            step={1}
            integer
          />
          <Choice label="population" value={source} options={SOURCES} onChange={(v) => set({ source: v })} />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={0} integer />
        </>
      }
      readouts={[
        { label: 'sd of the 3,000 means', value: formatNumber(result.spread) },
        { label: 'σ/√n', value: formatNumber(result.se) },
      ]}
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
