import { useCallback, useMemo, useState } from 'react'
import palette from '@design/palette.json'
import { cartesian, heatmap, lines, points } from 'omai-render/charts'
import { extentOf, type Figure, niceRange, padRange, type Range, unionRange } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { selfJoin } from '../_shared/matrix-profile'
import { twoScales } from '../_shared/synthetic'

const N = 500
const LENGTHS = Array.from({ length: 23 }, (_, k) => 8 + 4 * k)
const CAP = 0.5
const TIMES = Array.from({ length: N }, (_, i) => i)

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

/**
 * A pan matrix profile: one matrix profile per subsequence length, each divided by 2√m (the largest possible
 * z-normalised distance) so rows of different lengths share one scale. Dark cells are good motifs at that length.
 */
export function PanMatrixProfileFigure() {
  const tk = useTokens()
  const { values, set } = useParams({ seed: 3 })
  const { seed } = values

  const r = useMemo(() => {
    const { x, short, long } = twoScales(N, seed)
    const z: number[][] = []
    const best: number[] = []
    for (const m of LENGTHS) {
      const p = selfJoin(x, m).profile
      const row = Array.from({ length: N }, (_, i) => (i < p.length ? Math.min(p[i] / (2 * Math.sqrt(m)), CAP) : CAP))
      let b = 0
      for (let i = 0; i < p.length; i++) if (p[i] < p[b]) b = i
      z.push(row)
      best.push(b)
    }
    return { x, short, long, z, best }
  }, [seed])

  // The pan profile repaints only when the seed changes. The ramp runs dark at 0, so close matches are the dark cells.
  const surface = useMemo(
    () =>
      heatmap(r.z, { x: TIMES, y: LENGTHS, smooth: 'cells', ramp: [...palette.sequential].reverse(), range: [0, CAP], label: 'P / 2√m' }),
    [r.z],
  )
  const yRange = useHeldRange(fitted(r.x))
  const buildSeries = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'series', x: TIMES, y: r.x, colour: tk.muted, width: 1, opacity: 0.7 },
            { name: 'short pattern (length 20)', ...windows(r.x, r.short, 20), colour: tk.tab1, width: 2 },
            { name: 'long pattern (length 72)', ...windows(r.x, r.long, 72), colour: tk.tab2, width: 2 },
          ]),
        ],
        { figure: fig, x: { label: 'time', limits: [0, N - 1] }, y: { label: 'x', limits: yRange } },
      ),
    [r, tk, yRange],
  )
  const buildPan = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          surface,
          points([{ name: 'best motif at each length', x: r.best, y: LENGTHS, colour: tk.fg, symbol: 'diamond', size: 9 }]),
        ],
        {
          figure: fig,
          x: { label: 'subsequence start i', limits: [-0.5, N - 0.5] },
          y: { label: 'length m', limits: [LENGTHS[0] - 2, LENGTHS[LENGTHS.length - 1] + 2] },
        },
      ),
    [surface, r.best, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Motifs at every length"
      caption="Top: smooth noise with a short sawtooth planted twice (length 20) and a long wave planted twice (length 72). Bottom: the pan matrix profile. Row m is the matrix profile for subsequence length m, divided by 2√m so that every row lies between 0 and 1 (values above 0.5 are drawn at 0.5, as are positions too late to start a subsequence of that length). Dark cells are subsequences with a close match at that length. Diamonds mark the top motif of each row. The sawtooth is darkest at short lengths; the long wave darkens only as m approaches its own length. A single fixed m would show only one of the two."
      controls={<NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={20} step={1} integer />}
      readouts={[
        { label: 'short pattern at', value: r.short.join(', ') },
        { label: 'long pattern at', value: r.long.join(', ') },
        { label: `top motif at m = ${LENGTHS[3]}`, value: String(r.best[3]) },
        { label: `top motif at m = ${LENGTHS[16]}`, value: String(r.best[16]) },
      ]}
    >
      <div className="space-y-4">
        <ResponsiveChart aspect={720 / 180} narrowAspect={2.2} build={buildSeries} />
        <ResponsiveChart aspect={720 / 320} narrowAspect={1.3} build={buildPan} />
      </div>
    </FigureFrame>
  )
}
