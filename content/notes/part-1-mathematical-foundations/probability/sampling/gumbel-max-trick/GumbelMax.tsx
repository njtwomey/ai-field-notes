import { useCallback, useMemo, useState } from 'react'
import { cartesian, histogram, points } from 'omai-render/charts'
import { type Figure, niceRange, type Range, unionRange } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Generator } from 'omai-engine/random'
import { item } from 'omai-engine/tensor'

/** An axis range that grows to cover each new fit of the data and never shrinks, so the axis holds still. */
function useHeldRange(fit: Range): Range {
  const [held, setHeld] = useState<Range>(fit)
  const next = unionRange([held, fit]) ?? fit
  if (next[0] !== held[0] || next[1] !== held[1]) setHeld(next)
  return next
}

const SAMPLES = 4000
const BINS = 40
const gumbel = (u: number) => -Math.log(-Math.log(Math.min(Math.max(u, 1e-12), 1 - 1e-12)))

/** Bars 0.8 wide as weighted bins with empty gaps between: edges and bin centres for bars at the centres. */
function barBins(centres: readonly number[], width: number) {
  const edges = centres.flatMap((c) => [c - 0.4 * width, c + 0.4 * width])
  return { edges, centres: edges.slice(0, -1).map((e, i) => (e + (edges[i + 1] ?? e)) / 2) }
}
const CATEGORIES = [1, 2, 3]
const CATEGORY_BARS = barBins(CATEGORIES, 1)
const RELAXED_BARS = barBins(
  Array.from({ length: BINS }, (_, i) => (i + 0.5) / BINS),
  1 / BINS,
)
const gapped = (heights: readonly number[]) => heights.flatMap((h) => [h, 0]).slice(0, -1)

/**
 * Left: how often argmax(logits + Gumbel noise) picks each category, against the softmax probabilities. Right: the
 * first coordinate of Gumbel-softmax samples at temperature τ: near 0 or 1 when τ is small, near its mean when τ is
 * large.
 */
export function GumbelMax() {
  const tk = useTokens()
  const { values: state, set } = useParams({ l1: 1, l2: 0, l3: -0.5, tau: 0.5 })
  const logits = useMemo(() => [state.l1, state.l2, state.l3], [state.l1, state.l2, state.l3])

  const probs = useMemo(() => {
    const e = logits.map(Math.exp)
    const s = e[0] + e[1] + e[2]
    return e.map((v) => v / s)
  }, [logits])

  const { freq, relaxed, relaxedMean } = useMemo(() => {
    const r = new Generator(21)
    const counts = [0, 0, 0]
    const first: number[] = []
    for (let i = 0; i < SAMPLES; i++) {
      const perturbed = logits.map((l) => l + gumbel(item(r.uniform([]))))
      counts[perturbed.indexOf(Math.max(...perturbed))]++
      // Gumbel-softmax with the same noise: softmax(perturbed / τ), computed stably.
      const top = Math.max(...perturbed)
      const w = perturbed.map((v) => Math.exp((v - top) / state.tau))
      first.push(w[0] / (w[0] + w[1] + w[2]))
    }
    const hist = new Array<number>(BINS).fill(0)
    for (const y of first) hist[Math.min(Math.floor(y * BINS), BINS - 1)]++
    return {
      freq: counts.map((c) => c / SAMPLES),
      relaxed: hist.map((c) => (c * BINS) / SAMPLES),
      relaxedMean: first.reduce((a, b) => a + b, 0) / SAMPLES,
    }
  }, [logits, state.tau])

  const densityRange = useHeldRange(niceRange([0, Math.max(...relaxed) * 1.04]))

  const buildCategories = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          histogram(CATEGORY_BARS.centres, {
            bins: CATEGORY_BARS.edges,
            weights: gapped(freq),
            name: 'argmax frequency',
            colour: tk.tab0,
          }),
          points([{ name: 'softmax probability πₖ', x: CATEGORIES, y: probs, colour: tk.fg }]),
        ],
        { figure: fig, x: { label: 'category', limits: [0.4, 3.6] }, y: { label: 'probability', limits: [0, 1] } },
      ),
    [freq, probs, tk],
  )

  const buildRelaxed = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          histogram(RELAXED_BARS.centres, {
            bins: RELAXED_BARS.edges,
            weights: gapped(relaxed),
            name: 'y₁ of Gumbel-softmax samples',
            colour: tk.tab0,
          }),
        ],
        { figure: fig, x: { label: 'y₁', limits: [0, 1] }, y: { label: 'density', limits: densityRange } },
      ),
    [relaxed, densityRange, tk],
  )

  const logit = (label: string, value: number, onChange: (v: number) => void) => (
    <NumberField label={label} value={value} onChange={onChange} min={-3} max={3} step={0.1} />
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Sampling a category by perturbing its logits"
      caption="Add independent Gumbel noise to each logit and take the largest: over 4,000 draws, each category wins with exactly its softmax probability (left). Replacing the argmax by a softmax at temperature τ gives the Gumbel-softmax, a continuous sample on the simplex. The right panel shows its first coordinate. At small τ the samples are almost one-hot, so y₁ sits near 0 or 1. At large τ they flatten towards the centre of the simplex."
      controls={
        <>
          {logit('logit 1', state.l1, (l1) => set({ l1 }))}
          {logit('logit 2', state.l2, (l2) => set({ l2 }))}
          {logit('logit 3', state.l3, (l3) => set({ l3 }))}
          <NumberField
            label="temperature τ"
            value={state.tau}
            onChange={(tau) => set({ tau })}
            min={0.05}
            max={5}
            step={0.05}
          />
        </>
      }
      readouts={[
        ...probs.map((p, k) => ({
          label: `category ${k + 1}: π, frequency`,
          value: `${formatNumber(p)}, ${formatNumber(freq[k] ?? 0)}`,
        })),
        { label: 'mean of y₁', value: formatNumber(relaxedMean) },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart aspect={1.25} build={buildCategories} />
        <ResponsiveChart aspect={1.25} build={buildRelaxed} />
      </div>
    </FigureFrame>
  )
}
