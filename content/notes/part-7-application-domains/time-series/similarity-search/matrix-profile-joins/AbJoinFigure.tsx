import { useCallback, useMemo, useState } from 'react'
import { cartesian, type Layer, lines, points } from 'omai-render/charts'
import { extentOf, type Figure, niceRange, padRange, type Range, unionRange } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { abJoin } from '../_shared/matrix-profile'
import { sharedAndNovel } from '../_shared/synthetic'

const N = 400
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
 * The two AB-joins of two series. The minimum of P_AB finds the pattern the series share. The maximum of P_BA finds the
 * part of B with no counterpart anywhere in A.
 */
export function AbJoinFigure() {
  const tk = useTokens()
  const { values, set } = useParams({ m: 40, seed: 1 })
  const { m, seed } = values

  const r = useMemo(() => {
    const s = sharedAndNovel(N, seed)
    const ab = abJoin(s.a, s.b, m)
    const ba = abJoin(s.b, s.a, m)
    let shared = 0
    ab.profile.forEach((v, i) => {
      if (v < ab.profile[shared]) shared = i
    })
    let novel = 0
    ba.profile.forEach((v, i) => {
      if (v > ba.profile[novel]) novel = i
    })
    return {
      a: s.a,
      b: s.b,
      planted: s.shared,
      novel: s.novel,
      idx: Array.from(ab.profile, (_, i) => i),
      ab: Array.from(ab.profile),
      ba: Array.from(ba.profile),
      shared,
      match: ab.index[shared],
      novelFound: novel,
    }
  }, [m, seed])

  const aRange = useHeldRange(fitted(r.a))
  const bRange = useHeldRange(fitted(r.b))
  const dRange = useHeldRange(fitted([0, ...r.ab, ...r.ba]))
  const series = useCallback(
    (fig: Figure, label: string, y: number[], limits: Range, extra: Layer[]) =>
      cartesian([lines([{ name: label, x: TIMES, y, colour: tk.muted, width: 1, opacity: 0.7 }]), ...extra], {
        figure: fig,
        x: { label: 'time', limits: [0, N - 1] },
        y: { label, limits },
      }),
    [tk],
  )
  const buildA = useCallback(
    (fig: Figure) =>
      series(fig, 'A', r.a, aRange, [lines([{ name: 'shared pattern', ...windows(r.a, [r.shared], m), colour: tk.tab1, width: 2 }])]),
    [series, r, aRange, m, tk],
  )
  const buildB = useCallback(
    (fig: Figure) =>
      series(fig, 'B', r.b, bRange, [
        lines([
          { name: 'shared pattern', ...windows(r.b, [r.match], m), colour: tk.tab1, width: 2 },
          { name: 'novel in B', ...windows(r.b, [r.novelFound], m), colour: tk.tab2, width: 2 },
        ]),
      ]),
    [series, r, bRange, m, tk],
  )
  const buildProfiles = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'P_AB: each A subsequence to its nearest in B', x: r.idx, y: r.ab, colour: tk.tab0, width: 2 },
            { name: 'P_BA: each B subsequence to its nearest in A', x: r.idx, y: r.ba, colour: tk.tab3, width: 2 },
          ]),
          points([
            { name: 'shared (min of P_AB)', x: [r.shared], y: [r.ab[r.shared]], colour: tk.tab1, size: 9 },
            { name: 'novel (max of P_BA)', x: [r.novelFound], y: [r.ba[r.novelFound]], colour: tk.tab2, size: 9 },
          ]),
        ],
        { figure: fig, x: { label: 'subsequence start', limits: [0, N - 1] }, y: { label: 'distance', limits: [0, dRange[1]] } },
      ),
    [r, tk, dRange],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Joining two series"
      caption="Two series of smooth noise. Both contain the same bump-and-dip pattern at different places; only B also contains a sawtooth. Bottom: the two AB-join profiles. P_AB gives, for each length-m subsequence of A, the z-normalised distance to its nearest subsequence of B; P_BA is the reverse. The minimum of P_AB is the pattern the two series share, and its index points to the copy in B. The maximum of P_BA is the subsequence of B least like anything in A: the novel sawtooth. The two joins are not symmetric: P_AB never sees the sawtooth, because no subsequence of A needs it as a neighbour."
      controls={
        <>
          <NumberField label="subsequence length m" value={m} onChange={(v) => set({ m: v })} min={16} max={64} step={4} integer />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={20} step={1} integer />
        </>
      }
      readouts={[
        { label: 'shared pattern planted at', value: `A ${r.planted.a}, B ${r.planted.b}` },
        { label: 'min of P_AB at', value: `A ${r.shared} → B ${r.match}` },
        { label: 'its distance', value: formatNumber(r.ab[r.shared]) },
        { label: 'novel pattern planted at', value: `B ${r.novel}` },
        { label: 'max of P_BA at', value: `B ${r.novelFound}` },
      ]}
    >
      <div className="space-y-4">
        <ResponsiveChart aspect={720 / 150} narrowAspect={2.4} build={buildA} />
        <ResponsiveChart aspect={720 / 150} narrowAspect={2.4} build={buildB} />
        <ResponsiveChart aspect={720 / 200} narrowAspect={2} build={buildProfiles} />
      </div>
    </FigureFrame>
  )
}
