import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import { extentOf, type Figure, niceRange, padRange, type Range, unionRange } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { selfJoin } from '../_shared/matrix-profile'
import { beats } from '../_shared/synthetic'

const N = 480
const M = 40
/** The first three beats serve as a training prefix: with few earlier subsequences, every left distance is large. */
const PREFIX = 120

const argmax = (a: ArrayLike<number>, from: number) => {
  let best = from
  for (let i = from; i < a.length; i++) if (a[i] > a[best]) best = i
  return best
}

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
 * Twin anomalies. Two identical abnormal beats are each other's nearest neighbour, so the full matrix profile is low at
 * both. The left matrix profile compares each subsequence only with the past, so the first twin has no match and stands
 * out: the left discord that DAMP searches for.
 */
export function LeftDiscordFigure() {
  const tk = useTokens()
  const { values, set } = useParams({ seed: 1 })
  const { seed } = values

  const r = useMemo(() => {
    const { x, starts } = beats(N, seed, 0.03, [5, 10])
    const p = selfJoin(x, M)
    const idx = Array.from(p.profile, (_, i) => i).slice(PREFIX)
    return {
      x,
      t: x.map((_, i) => i),
      twins: [starts[5], starts[10]],
      p,
      idx,
      profile: Array.from(p.profile).slice(PREFIX),
      left: Array.from(p.left).slice(PREFIX),
      fullMax: argmax(p.profile, PREFIX),
      leftMax: argmax(p.left, PREFIX),
    }
  }, [seed])

  const xRange = useHeldRange([0, N - 1])
  const yRange = useHeldRange(fitted(r.x))
  const dRange = useHeldRange(fitted([0, ...r.profile, ...r.left]))
  const buildSeries = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'series', x: r.t, y: r.x, colour: tk.muted, width: 1, opacity: 0.7 },
            { name: 'abnormal beat', ...windows(r.x, r.twins, M), colour: tk.tab2, width: 2 },
          ]),
        ],
        { figure: fig, x: { label: 'time', limits: xRange }, y: { label: 'x', limits: yRange } },
      ),
    [r, tk, xRange, yRange],
  )
  const buildProfiles = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'matrix profile', x: r.idx, y: r.profile, colour: tk.tab0, width: 2 },
            { name: 'left matrix profile', x: r.idx, y: r.left, colour: tk.tab1, width: 2 },
          ]),
          points([
            {
              name: 'maximum of each',
              x: [r.fullMax, r.leftMax],
              y: [r.p.profile[r.fullMax], r.p.left[r.leftMax]],
              colour: tk.fg,
              size: 9,
            },
          ]),
        ],
        { figure: fig, x: { label: 'subsequence start i', limits: xRange }, y: { label: 'distance', limits: [0, dRange[1]] } },
      ),
    [r, tk, xRange, dRange],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The left matrix profile catches twin anomalies"
      caption={`Top: heartbeat-like beats in which the same abnormal beat occurs twice. Bottom: the matrix profile and the left matrix profile for m = ${M}, after a training prefix of ${PREFIX} samples. The two abnormal beats match each other, so the full matrix profile is low at both and its maximum falls elsewhere. The left matrix profile compares each subsequence only with earlier ones. The first abnormal beat has no earlier match, so the left profile peaks there. The second one matches the first and stays low: once an anomaly has been seen, a repeat of it is no longer new.`}
      controls={<NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={20} step={1} integer />}
      readouts={[
        { label: 'abnormal beats start at', value: r.twins.join(', ') },
        { label: 'matrix profile maximum at', value: String(r.fullMax) },
        { label: 'left matrix profile maximum at', value: String(r.leftMax) },
        { label: 'left discord score', value: formatNumber(r.p.left[r.leftMax]) },
      ]}
    >
      <div className="space-y-4">
        <ResponsiveChart aspect={720 / 200} narrowAspect={2} build={buildSeries} />
        <ResponsiveChart aspect={720 / 220} narrowAspect={1.8} build={buildProfiles} />
      </div>
    </FigureFrame>
  )
}
