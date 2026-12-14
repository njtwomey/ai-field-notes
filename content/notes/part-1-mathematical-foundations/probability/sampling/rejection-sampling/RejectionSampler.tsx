import { useCallback, useMemo } from 'react'
import { cartesian, histogram, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Generator } from 'omai-engine/random'
import { item, linspace, toFlat } from 'omai-engine/tensor'

const bump = (x: number, mu: number, sd: number) => Math.exp(-0.5 * ((x - mu) / sd) ** 2)
const unnormalised = (x: number) => 0.6 * bump(x, 0.3, 0.08) + 0.4 * bump(x, 0.72, 0.1)

// Normalise the target on [0, 1] once, by the trapezoid rule, so that the acceptance rate is exactly 1/M.
const GRID = toFlat(linspace(0, 1, 2001))
const Z = GRID.reduce((s, x, i) => s + (i === 0 || i === GRID.length - 1 ? 0.5 : 1) * unnormalised(x), 0) / 2000
const target = (x: number) => unnormalised(x) / Z
const PEAK = Math.max(...GRID.map(target))
const BINS = 40

const WIDTH = 1 / BINS
/** Bars 0.8 of a bin wide, as weighted bins with empty gaps between. */
const BAR_EDGES = Array.from({ length: BINS }, (_, i) => [(i + 0.1) * WIDTH, (i + 0.9) * WIDTH]).flat()
const BAR_CENTRES = BAR_EDGES.slice(0, -1).map((e, i) => (e + (BAR_EDGES[i + 1] ?? e)) / 2)
const CURVE_X = toFlat(linspace(0, 1, 301))
const CURVE_Y = CURVE_X.map(target)

/**
 * Rejection sampling from a two-bump density on [0, 1] with a uniform proposal. Each proposal x gets a height
 * u · M · q(x); it is accepted when the height falls under the target density.
 */
export function RejectionSampler() {
  const tk = useTokens()
  const { values: state, set } = useParams({ m: 3, n: 1500 })

  const { proposals, heights, rate } = useMemo(() => {
    const r = new Generator(4)
    const accepted = { x: [] as number[], y: [] as number[] }
    const rejected = { x: [] as number[], y: [] as number[] }
    const kept: number[] = []
    for (let i = 0; i < state.n; i++) {
      const x = item(r.uniform([]))
      const h = item(r.uniform([])) * state.m
      const ok = h <= target(x)
      const into = ok ? accepted : rejected
      into.x.push(x)
      into.y.push(h)
      if (ok) kept.push(x)
    }
    const counts = new Array<number>(BINS).fill(0)
    for (const x of kept) counts[Math.min(Math.floor(x * BINS), BINS - 1)]++
    return {
      proposals: { accepted, rejected },
      heights: counts.map((c) => (kept.length ? c / (kept.length * WIDTH) : 0)),
      rate: kept.length / state.n,
    }
  }, [state.m, state.n])

  const valid = state.m >= PEAK

  const buildProposals = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          // One point set per class, each in its own colour and marker.
          points(
            [
              { name: 'accepted', ...proposals.accepted, colour: tk.tab0, symbol: 'circle', size: 5 },
              { name: 'rejected', ...proposals.rejected, colour: tk.tab1, symbol: 'rect', size: 5 },
            ].filter((p) => p.x.length > 0),
          ),
          lines([
            { name: 'target p(x)', x: CURVE_X, y: CURVE_Y, colour: tk.tab2 },
            { name: 'envelope M·q(x)', x: [0, 1], y: [state.m, state.m], colour: tk.tab3, dash: 'dashed' },
          ]),
        ],
        { figure: fig, x: { label: 'x', limits: [0, 1] }, y: { label: 'height u·M·q(x)', limits: [0, 6] } },
      ),
    [proposals, state.m, tk],
  )

  const buildHistogram = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          histogram(BAR_CENTRES, {
            bins: BAR_EDGES,
            weights: heights.flatMap((h) => [h, 0]).slice(0, -1),
            name: 'accepted samples',
            colour: tk.tab0,
          }),
          lines([{ name: 'target p(x)', x: CURVE_X, y: CURVE_Y, colour: tk.tab2 }]),
        ],
        { figure: fig, x: { label: 'x', limits: [0, 1] }, y: { label: 'density', limits: [0, 4] } },
      ),
    [heights, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Accept what falls under the curve"
      caption="Each proposal $x$ is drawn uniformly on $[0, 1]$ and given a uniform height between 0 and $M$. It is kept when the height falls under the target density. Kept points are uniform under the curve, so their $x$ values follow the target. A larger $M$ wastes more proposals: the acceptance rate is $1/M$. When $M$ drops below the peak of the target, the envelope no longer covers it, the tops of the bumps are cut off, and the histogram on the right is wrong."
      controls={
        <>
          <NumberField
            label="envelope constant M"
            value={state.m}
            onChange={(m) => set({ m })}
            min={1}
            max={6}
            step={0.1}
          />
          <NumberField
            label="proposals"
            value={state.n}
            onChange={(n) => set({ n })}
            min={200}
            max={4000}
            step={100}
            integer
          />
        </>
      }
      readouts={[
        { label: 'acceptance rate', value: `${(100 * rate).toFixed(1)}%` },
        { label: '1/M', value: `${(100 / state.m).toFixed(1)}%` },
        { label: 'peak of p', value: formatNumber(PEAK) },
        { label: 'envelope', value: valid ? 'covers p' : 'too low: biased' },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart aspect={1.2} build={buildProposals} />
        <ResponsiveChart aspect={1.2} build={buildHistogram} />
      </div>
    </FigureFrame>
  )
}
