import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import { extentOf, type Figure, niceRange, padRange, type Range, unionRange } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { exclusionZone, mass, movingStats } from '../_shared/matrix-profile'
import { beats } from '../_shared/synthetic'

const N = 480
const TIMES = Array.from({ length: N }, (_, i) => i)

/** An axis range that only grows (aifn `hold: 'union'`), and starts again when `key` changes. */
function useHeldRange(fit: Range, key = ''): Range {
  const [held, setHeld] = useState<{ key: string; range: Range }>({ key, range: fit })
  const next = held.key === key ? (unionRange([held.range, fit]) ?? fit) : fit
  if (held.key !== key || next[0] !== held.range[0] || next[1] !== held.range[1]) setHeld({ key, range: next })
  return next
}

const fitted = (values: Iterable<number>): Range => niceRange(padRange(extentOf([...values]) ?? [-1, 1], 0.04))

/** Windows of length m starting at each start, as one curve broken by NaN (one legend entry). */
const windows = (x: readonly number[], starts: readonly number[], m: number) => ({
  x: starts.flatMap((s, k) => [...(k === 0 ? [] : [Number.NaN]), ...Array.from({ length: m }, (_, j) => s + j)]),
  y: starts.flatMap((s, k) => [...(k === 0 ? [] : [Number.NaN]), ...Array.from({ length: m }, (_, j) => x[s + j])]),
})

/**
 * One query against a whole series. The query is the length-m subsequence starting at q; MASS computes its distance to
 * every subsequence with one FFT convolution. Minima are its matches; the exclusion zone around q hides trivial ones.
 */
export function DistanceProfileExplorer() {
  const tk = useTokens()
  const { values, set } = useParams({ m: 40, q: 130, seed: 2 })
  const { m, seed } = values

  const data = useMemo(() => beats(N, seed, 0.04, [7]), [seed])
  const r = useMemo(() => {
    const start = Math.min(values.q, N - m)
    const query = data.x.slice(start, start + m)
    const profile = mass(query, data.x, movingStats(data.x, m))
    const e = exclusionZone(m)
    let best = -1
    profile.forEach((d, i) => {
      if (Math.abs(i - start) > e && (best < 0 || d < profile[best])) best = i
    })
    return { start, profile: Array.from(profile), best, e }
  }, [data, m, values.q])

  const yRange = useHeldRange(fitted(data.x), String(seed))
  const dRange = useHeldRange(fitted([0, ...r.profile]))
  const buildSeries = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'series', x: TIMES, y: data.x, colour: tk.muted, width: 1, opacity: 0.7 },
            { name: 'query', ...windows(data.x, [r.start], m), colour: tk.tab1, width: 2 },
            { name: 'nearest match', ...windows(data.x, [r.best], m), colour: tk.tab2, width: 2 },
          ]),
        ],
        { figure: fig, x: { label: 'time', limits: [0, N - 1] }, y: { label: 'x', limits: yRange } },
      ),
    [data, r, m, tk, yRange],
  )
  const buildProfile = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'distance profile', x: r.profile.map((_, i) => i), y: r.profile, colour: tk.tab0, width: 2 }]),
          points([{ name: 'nearest match', x: [r.best], y: [r.profile[r.best]], colour: tk.tab2, size: 9 }]),
        ],
        { figure: fig, x: { label: 'subsequence start i', limits: [0, N - 1] }, y: { label: 'distance', limits: [0, dRange[1]] } },
      ),
    [r, tk, dRange],
  )
  const setQuery = (v: number) => set({ q: Math.round(Math.min(Math.max(v, 0), N - m)) })

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The distance profile of one query"
      caption="Top: a heartbeat-like series with one abnormal beat; the query is the highlighted subsequence starting at the dashed line (drag it). Bottom: the distance profile, the z-normalised distance from the query to every subsequence, computed by MASS with one FFT convolution. It dips to near 0 wherever another beat aligns with the query and rises between them. The profile is exactly 0 at the query itself; matches inside the exclusion zone around it are trivial and ignored. Drag the query onto the abnormal beat and every other position is far away."
      controls={
        <>
          <NumberField label="subsequence length m" value={m} onChange={(v) => set({ m: v })} min={8} max={80} step={4} ladder={[8, 20, 40, 80]} integer />
          <NumberField label="query start q (at most N − m)" value={values.q} onChange={setQuery} min={0} max={N - 8} step={1} integer />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={0} step={1} integer />
        </>
      }
      readouts={[
        { label: 'query at', value: String(r.start) },
        { label: 'nearest non-trivial match at', value: String(r.best) },
        { label: 'its distance', value: formatNumber(r.profile[r.best]) },
        { label: 'largest possible, 2√m', value: formatNumber(2 * Math.sqrt(m)) },
      ]}
    >
      <div className="space-y-4">
        <ResponsiveChart
          aspect={720 / 200}
          narrowAspect={2}
          build={buildSeries}
          overlay={<DraggableLine axis="x" value={r.start} onChange={setQuery} min={0} max={N - m} step={1} label="query" />}
        />
        <ResponsiveChart aspect={720 / 200} narrowAspect={2} build={buildProfile} />
      </div>
    </FigureFrame>
  )
}
