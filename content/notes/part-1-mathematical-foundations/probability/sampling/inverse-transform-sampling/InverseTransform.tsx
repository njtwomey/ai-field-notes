import { useCallback, useMemo, useState } from 'react'
import { cartesian, histogram, lines, points } from 'omai-render/charts'
import { type Figure, niceRange, type Range, unionRange } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  Select,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { cauchy, exponential, gumbel, logistic } from 'omai-engine/dists'
import { key, uniform } from 'omai-engine/random'
import { histogram as binCounts } from 'omai-engine/stats'
import { item, linspace, sum, toFlat } from 'omai-engine/tensor'

/** An axis range that grows to cover each new fit of the data and never shrinks, so the axis holds still. */
function useHeldRange(fit: Range): Range {
  const [held, setHeld] = useState<Range>(fit)
  const next = unionRange([held, fit]) ?? fit
  if (next[0] !== held[0] || next[1] !== held[1]) setHeld(next)
  return next
}

/** Four standard laws with closed-form quantile functions, each with the x range its panels show. */
const FAMILIES = {
  exponential: { name: 'Exponential', law: exponential(1), range: [0, 6] },
  gumbel: { name: 'Gumbel', law: gumbel(0, 1), range: [-3, 7] },
  logistic: { name: 'Logistic', law: logistic(0, 1), range: [-8, 8] },
  cauchy: { name: 'Cauchy', law: cauchy(0, 1), range: [-10, 10] },
} as const
type Choice = keyof typeof FAMILIES
const BINS = 40

const FAMILY_OPTIONS = (Object.keys(FAMILIES) as Choice[]).map((c) => ({ value: c, label: FAMILIES[c].name }))

/**
 * Left: the cdf, with a uniform draw u mapped across to F⁻¹(u). Right: a histogram of many such draws against the pdf.
 */
export function InverseTransform() {
  const tk = useTokens()
  const { values: state, set } = useParams({ family: 'exponential' as Choice, u: 0.7, n: 1000 })
  const { u, n } = state
  const d = FAMILIES[state.family].law
  const [lo, hi] = FAMILIES[state.family].range
  const x = item(d.ppf(u))

  const cdf = useMemo(() => {
    const grid = linspace(lo, hi, 300)
    return { x: toFlat(grid), y: toFlat(d.cdf(grid)) }
  }, [d, lo, hi])
  const clamped = Math.min(Math.max(x, lo), hi)

  const hist = useMemo(() => {
    // n uniform draws (the first n of one fixed sequence) mapped through the quantile function in one call.
    const samples = d.ppf(uniform(key(11), [n]))
    const width = (hi - lo) / BINS
    const binned = binCounts(samples, { bins: BINS, range: [lo, hi] })
    const counts = toFlat(binned.counts)
    // Bars 0.8 of a bin wide, as weighted bins with empty gaps between; normalised by all n draws, so mass
    // outside the plotted range is missing from the bars.
    const edges = counts.flatMap((_, i) => [lo + (i + 0.1) * width, lo + (i + 0.9) * width])
    const centres = edges.slice(0, -1).map((e, i) => (e + (edges[i + 1] ?? e)) / 2)
    const heights = counts.map((c) => c / (n * width))
    const grid = linspace(lo, hi, 300)
    return {
      edges,
      centres,
      weights: heights.flatMap((h) => [h, 0]).slice(0, -1),
      top: Math.max(...heights),
      pdf: { x: toFlat(grid), y: toFlat(d.prob(grid)) },
      inRange: item(sum(binned.counts)) / n,
    }
  }, [d, lo, hi, n])
  const densityRange = useHeldRange(niceRange([0, Math.max(hist.top, ...hist.pdf.y) * 1.04]))

  const buildCdf = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          // The mapping: across from u to the curve, then down to x.
          lines([
            { x: [lo, clamped, clamped], y: [u, u, 0], colour: tk.muted, width: 1 },
            { name: 'cdf F(x)', ...cdf, colour: tk.tab0 },
          ]),
          points([
            { name: 'u', x: [lo], y: [u], colour: tk.tab1 },
            { name: 'x = F⁻¹(u)', x: [clamped], y: [0], colour: tk.fg },
          ]),
        ],
        { figure: fig, x: { label: 'x', limits: [lo, hi] }, y: { label: 'u = F(x)', limits: [0, 1] } },
      ),
    [cdf, lo, hi, u, clamped, tk],
  )

  const buildHistogram = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          histogram(hist.centres, { bins: hist.edges, weights: hist.weights, name: 'samples', colour: tk.tab0 }),
          lines([{ name: 'pdf', ...hist.pdf, colour: tk.tab1 }]),
        ],
        { figure: fig, x: { label: 'x', limits: [lo, hi] }, y: { label: 'density', limits: densityRange } },
      ),
    [hist, lo, hi, densityRange, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="From uniform numbers to any distribution"
      caption="Move u with the slider or drag the dashed line on the cdf: u maps across to the cdf and down to x = F⁻¹(u). Many uniform draws mapped this way form a histogram that matches the pdf. Only the quantile function changes between distributions."
      controls={
        <>
          <Select
            label="distribution"
            value={state.family}
            onChange={(family) => set({ family })}
            options={FAMILY_OPTIONS}
          />
          <NumberField
            label="uniform draw u"
            value={u}
            onChange={(v) => set({ u: v })}
            min={0.01}
            max={0.99}
            step={0.01}
          />
          <NumberField
            label="samples"
            value={n}
            onChange={(v) => set({ n: v })}
            min={10}
            max={30000}
            integer
            log
            ladder={[100, 1000, 10000, 30000]}
          />
        </>
      }
      readouts={[
        { label: 'u', value: formatNumber(u) },
        { label: 'x = F⁻¹(u)', value: formatNumber(x) },
        { label: 'samples inside the plotted range', value: `${(100 * hist.inRange).toFixed(1)}%` },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart
          aspect={1.2}
          build={buildCdf}
          overlay={
            <DraggableLine
              axis="y"
              value={u}
              onChange={(v) => set({ u: v })}
              min={0.01}
              max={0.99}
              step={0.01}
              label="u"
            />
          }
        />
        <ResponsiveChart aspect={1.2} build={buildHistogram} />
      </div>
    </FigureFrame>
  )
}
