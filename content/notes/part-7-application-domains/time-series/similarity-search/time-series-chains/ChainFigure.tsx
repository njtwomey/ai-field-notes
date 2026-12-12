import { useCallback, useMemo, useState } from 'react'
import { cartesian, type Curve, lines } from 'omai-render/charts'
import { extentOf, type Figure, niceRange, padRange, type Range, unionRange } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { longestChain, movingStats, selfJoin } from '../_shared/matrix-profile'
import { driftingPattern } from '../_shared/synthetic'

const N = 560
const M = 40
const OFFSETS = Array.from({ length: M }, (_, k) => k)

/** An axis range that only grows (aifn `hold: 'union'`). */
function useHeldRange(fit: Range): Range {
  const [held, setHeld] = useState<Range>(fit)
  const next = unionRange([held, fit]) ?? fit
  if (next[0] !== held[0] || next[1] !== held[1]) setHeld(next)
  return next
}

const fitted = (values: Iterable<number>): Range => niceRange(padRange(extentOf([...values]) ?? [-1, 1], 0.04))

/** Windows of length m starting at each start, as one curve broken by NaN (one legend entry). */
const windows = (x: readonly number[], starts: readonly number[], m: number) => ({
  x: starts.flatMap((s, k) => [...(k === 0 ? [] : [Number.NaN]), ...Array.from({ length: m }, (_, j) => s + j)]),
  y: starts.flatMap((s, k) => [...(k === 0 ? [] : [Number.NaN]), ...Array.from({ length: m }, (_, j) => x[s + j])]),
})

/** Several curves over the same x as one curve broken by NaN (one legend entry). */
const stacked = (x: readonly number[], ys: readonly number[][]) => ({
  x: ys.flatMap((_, k) => [...(k === 0 ? [] : [Number.NaN]), ...x]),
  y: ys.flatMap((y, k) => [...(k === 0 ? [] : [Number.NaN]), ...y]),
})

/**
 * A time-series chain on a pattern that drifts. Each occurrence's right nearest neighbour is the next occurrence, and
 * that one's left nearest neighbour points back, so following the confirmed links recovers the occurrences in order.
 */
export function ChainFigure() {
  const tk = useTokens()
  const { values, set } = useParams({ seed: 1 })
  const { seed } = values

  const r = useMemo(() => {
    const { x, starts } = driftingPattern(N, seed)
    const p = selfJoin(x, M)
    const chain = longestChain(p.rightIndex, p.leftIndex)
    const { mean, sd } = movingStats(x, M)
    // Chain members z-normalised, as the matrix profile compares them.
    const members = chain.map((s) => Array.from({ length: M }, (_, k) => (x[s + k] - mean[s]) / sd[s]))
    return { x, t: x.map((_, i) => i), starts, chain, members }
  }, [seed])

  const last = r.chain.length - 1
  const middle = r.chain.slice(1, Math.max(1, last))
  const seriesCurves = useMemo((): Curve[] => {
    const curves: Curve[] = [{ name: 'series', x: r.t, y: r.x, colour: tk.muted, width: 1, opacity: 0.7 }]
    if (r.chain.length > 0) curves.push({ name: 'first member', ...windows(r.x, [r.chain[0]], M), colour: tk.tab0, width: 2 })
    if (middle.length > 0) curves.push({ name: 'intermediate members', ...windows(r.x, middle, M), colour: tk.tab1, width: 2 })
    if (last > 0) curves.push({ name: 'last member', ...windows(r.x, [r.chain[last]], M), colour: tk.tab2, width: 2 })
    return curves
  }, [r, tk, middle, last])
  const memberCurves = useMemo((): Curve[] => {
    const curves: Curve[] = []
    if (r.members.length > 2)
      curves.push({ name: 'intermediate members', ...stacked(OFFSETS, r.members.slice(1, last)), colour: tk.muted, width: 1, opacity: 0.7 })
    if (r.members.length > 0) curves.push({ name: 'first member', x: OFFSETS, y: r.members[0], colour: tk.tab0, width: 2 })
    if (last > 0) curves.push({ name: 'last member', x: OFFSETS, y: r.members[last], colour: tk.tab2, width: 2 })
    return curves
  }, [r, tk, last])

  const yRange = useHeldRange(fitted(r.x))
  const zRange = useHeldRange(fitted(r.members.flat()))
  const buildSeries = useCallback(
    (fig: Figure) =>
      cartesian([lines(seriesCurves)], { figure: fig, x: { label: 'time', limits: [0, N - 1] }, y: { label: 'x', limits: yRange } }),
    [seriesCurves, yRange],
  )
  const buildMembers = useCallback(
    (fig: Figure) =>
      cartesian([lines(memberCurves)], {
        figure: fig,
        x: { label: 'offset within subsequence', limits: [0, M - 1] },
        y: { label: 'z-normalised', limits: zRange },
      }),
    [memberCurves, zRange],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A chain follows a drifting pattern"
      caption={`Top: smooth noise with one pattern planted ${r.starts.length} times. Each copy has a second bump that grows from nothing to the height of the first, so each copy resembles its neighbours in time while the first and last copies differ. The highlighted windows (m = ${M}) are the longest time-series chain: each member's nearest neighbour to the right is the next member, and that member's nearest neighbour to the left points back. Bottom: the chain members z-normalised and overlaid; the shape evolves from the first member to the last. Chain members may start a few samples before each planted copy, because every window includes the same stretch of background before it.`}
      controls={<NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={20} step={1} integer />}
      readouts={[
        { label: 'chain length', value: String(r.chain.length) },
        { label: 'chain starts', value: r.chain.join(', ') },
        { label: 'patterns planted at', value: r.starts.join(', ') },
      ]}
    >
      <div className="space-y-4">
        <ResponsiveChart aspect={720 / 200} narrowAspect={2} build={buildSeries} />
        <ResponsiveChart aspect={720 / 200} narrowAspect={2} build={buildMembers} />
      </div>
    </FigureFrame>
  )
}
