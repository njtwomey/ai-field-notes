import { useCallback, useState } from 'react'
import { cartesian, histogram, type Layer, lines } from 'omai-render/charts'
import { type Figure, niceRange, type Range, unionRange } from 'omai-render/figure'
import {
  Choice,
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { binomial, exponential, poisson } from 'omai-engine/dists'
import { item, linspace, toFlat } from 'omai-engine/tensor'

type DistId = 'exponential' | 'poisson' | 'binomial'

/** Three laws with their plotted x range; discrete laws are drawn as bars on the integers of the range. */
const LAWS = {
  exponential: { label: 'exponential', law: exponential(1), discrete: false, range: [0, 6] },
  poisson: { label: 'Poisson', law: poisson(4), discrete: true, range: [0, 14] },
  binomial: { label: 'binomial', law: binomial(20, 0.3), discrete: true, range: [0, 20] },
} as const

/** Multiples of the mean (Markov) or of the standard deviation (Chebyshev) plotted on the bound chart. */
const MULTIPLES = toFlat(linspace(0.25, 6, 116))

type Bound = 'markov' | 'chebyshev'
const BOUNDS: { value: Bound; label: string }[] = [
  { value: 'markov', label: 'Markov' },
  { value: 'chebyshev', label: 'Chebyshev' },
]
const DISTS: { value: DistId; label: string }[] = (Object.keys(LAWS) as DistId[]).map((k) => ({
  value: k,
  label: LAWS[k].label,
}))
/** The threshold multiple, snapped to its step and kept in range. */
const toMultiple = (v: number) => Math.min(6, Math.max(0.25, Number((Math.round(v / 0.05) * 0.05).toFixed(2))))

/** An axis range that grows to cover each new fit of the data and never shrinks, so the axis holds still. */
function useHeldRange(fit: Range): Range {
  const [held, setHeld] = useState<Range>(fit)
  const next = unionRange([held, fit]) ?? fit
  if (next[0] !== held[0] || next[1] !== held[1]) setHeld(next)
  return next
}

/** Bars of the pmf at the integers ks, 0.8 wide (empty bins between them); null for no bars. */
function massBars(ks: number[], pk: number[], name: string, colour: string): Layer | null {
  if (ks.length === 0) return null
  return histogram(ks, { bins: ks.flatMap((k) => [k - 0.4, k + 0.4]), weights: pk, name, colour, opacity: 1 })
}

/**
 * The exact tail probability of a chosen distribution against the Markov or Chebyshev bound, as the threshold moves.
 * Thresholds are in multiples of the mean (Markov: a = c·E[X], bound 1/c) or of σ (Chebyshev: bound 1/k²).
 */
export function TailBounds() {
  const tk = useTokens()
  // One threshold per bound, so switching the bound keeps each bound's own value.
  const { values: state, set } = useParams({
    bound: 'markov' as Bound,
    markovC: 2,
    chebyshevC: 2,
    id: 'exponential' as DistId,
  })
  const bound = state.bound
  const c = bound === 'markov' ? state.markovC : state.chebyshevC
  const setMultiple = (v: number) =>
    set(bound === 'markov' ? { markovC: toMultiple(v) } : { chebyshevC: toMultiple(v) })
  const { law, discrete, range } = LAWS[state.id]
  const d = {
    discrete,
    // One vector call per array of points: the bound chart and the density are recomputed on every drag.
    cdf: (xs: number[]) => toFlat(law.cdf(xs)),
    density: (xs: number[]) => toFlat(law.prob(xs)),
  }
  const mu = item(law.mean())
  const sigma = Math.sqrt(item(law.variance()))

  // P(X ≥ t) and P(X ≤ t) at every t, exact for discrete and continuous laws.
  const upper = (ts: number[]) => {
    const at = d.discrete ? ts.map((t) => Math.ceil(t) - 1) : ts
    const cdf = d.cdf(at)
    return ts.map((_, i) => (d.discrete && at[i] < 0 ? 1 : 1 - cdf[i]))
  }
  const lower = (ts: number[]) => {
    const at = d.discrete ? ts.map((t) => Math.floor(t)) : ts
    const cdf = d.cdf(at)
    return ts.map((_, i) => (d.discrete && at[i] < 0 ? 0 : cdf[i]))
  }
  const exacts = (cs: number[]) => {
    if (bound === 'markov') return upper(cs.map((c) => c * mu))
    const below = lower(cs.map((c) => mu - c * sigma))
    const above = upper(cs.map((c) => mu + c * sigma))
    return cs.map((_, i) => below[i] + above[i])
  }
  const limit = (c: number) => Math.min(1, bound === 'markov' ? 1 / c : 1 / (c * c))

  const cuts = bound === 'markov' ? [c * mu] : [mu - c * sigma, mu + c * sigma]
  const inTail = (x: number) => (bound === 'markov' ? x >= cuts[0] : x <= cuts[0] || x >= cuts[1])

  const density = ((): { layers: Layer[]; peak: number } => {
    const [lo, hi] = range
    if (d.discrete) {
      const ks = Array.from({ length: hi - lo + 1 }, (_, i) => lo + i)
      const pmf = d.density(ks)
      const tail = ks.filter(inTail)
      const body = ks.filter((k) => !inTail(k))
      const layers = [
        massBars(
          body,
          body.map((k) => pmf[k - lo]),
          'pmf',
          tk.tab0,
        ),
        massBars(
          tail,
          tail.map((k) => pmf[k - lo]),
          'tail',
          tk.tab1,
        ),
      ].filter((l): l is Layer => l !== null)
      return { layers, peak: Math.max(...pmf) }
    }
    const grid = linspace(lo, hi, 300)
    const xs = toFlat(grid)
    const pdf = toFlat(law.prob(grid))
    const indices = xs.map((_, i) => i)
    // One shaded region per side, so the two Chebyshev tails are not joined across the middle.
    const regions = [
      indices.filter((i) => xs[i] <= cuts[0] && bound === 'chebyshev'),
      indices.filter((i) => xs[i] >= cuts[cuts.length - 1]),
    ]
    const layers = [
      lines([
        { name: 'pdf', x: xs, y: pdf, colour: tk.tab0 },
        ...regions
          .filter((r) => r.length > 0)
          .map((r) => ({
            name: 'tail',
            x: r.map((i) => xs[i]),
            y: r.map((i) => pdf[i]),
            area: 0.25,
            colour: tk.tab1,
          })),
      ]),
    ]
    return { layers, peak: Math.max(...pdf) }
  })()

  const boundCurves = [
    { name: 'exact tail probability', x: MULTIPLES, y: exacts(MULTIPLES), colour: tk.tab1 },
    {
      name: bound === 'markov' ? 'Markov bound 1/c' : 'Chebyshev bound 1/k²',
      x: MULTIPLES,
      y: MULTIPLES.map(limit),
      dash: 'dashed' as const,
      colour: tk.tab2,
    },
  ]

  const p = exacts([c])[0]
  const b = limit(c)
  // The density axis covers every law shown so far and starts at zero; its top grows with the tallest density.
  const xRange = useHeldRange([range[0], range[1]])
  const yRange = useHeldRange(niceRange([0, density.peak * 1.04]))
  const buildDensity = useCallback(
    (fig: Figure) =>
      cartesian(density.layers, {
        figure: fig,
        x: { label: 'x', limits: xRange },
        y: { label: d.discrete ? 'P(X = x)' : 'density', limits: yRange },
      }),
    [density.layers, xRange, yRange, d.discrete],
  )
  const buildBound = useCallback(
    (fig: Figure) =>
      cartesian([lines(boundCurves)], {
        figure: fig,
        x: { label: bound === 'markov' ? 'c = a / E[X]' : 'k', limits: [0, 6] },
        y: { label: 'probability', limits: [0, 1] },
      }),
    [boundCurves, bound],
  )

  // The threshold itself is draggable: on the density at a (or at μ ± kσ), and on the bound chart at c (or k).
  const densityHandles = cuts.map((x, i) => {
    const below = bound === 'chebyshev' && i === 0
    return (
      <DraggableLine
        key={i}
        axis="x"
        value={x}
        label={bound === 'markov' ? 'a' : below ? 'μ − kσ' : 'μ + kσ'}
        min={bound === 'markov' ? 0.25 * mu : below ? mu - 6 * sigma : mu + 0.25 * sigma}
        max={bound === 'markov' ? 6 * mu : below ? mu - 0.25 * sigma : mu + 6 * sigma}
        onChange={(v) => setMultiple(bound === 'markov' ? v / mu : Math.abs(v - mu) / sigma)}
      />
    )
  })

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Tail bounds against exact tails"
      caption="Left: the distribution, with the tail event shaded. Right: the exact tail probability and the bound as the threshold moves. Markov uses a = c·E[X] and gives 1/c; Chebyshev uses μ ± kσ and gives 1/k². Drag a threshold line on either chart. The bounds hold for every distribution, so for any particular one they are loose."
      controls={
        <>
          <Choice label="bound" value={state.bound} options={BOUNDS} onChange={(v) => set({ bound: v })} />
          <NumberField
            label={bound === 'markov' ? 'threshold c (× mean)' : 'threshold k (× σ)'}
            value={c}
            onChange={setMultiple}
            min={0.25}
            max={6}
            step={0.05}
          />
          <Choice label="distribution" value={state.id} options={DISTS} onChange={(v) => set({ id: v })} />
        </>
      }
      readouts={[
        { label: 'mean', value: formatNumber(mu) },
        { label: 'σ', value: formatNumber(sigma) },
        { label: 'exact', value: formatNumber(p) },
        { label: 'bound', value: formatNumber(b) },
        { label: 'bound ÷ exact', value: p > 0 ? formatNumber(b / p) : '∞' },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart aspect={1.17} narrowAspect={1.4} build={buildDensity} overlay={<>{densityHandles}</>} />
        <ResponsiveChart
          aspect={1.17}
          narrowAspect={1.4}
          build={buildBound}
          overlay={
            <DraggableLine
              axis="x"
              value={c}
              onChange={setMultiple}
              min={0.25}
              max={6}
              step={0.05}
              label={bound === 'markov' ? 'c' : 'k'}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
