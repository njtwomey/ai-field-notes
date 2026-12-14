import { useCallback, useEffect, useMemo } from 'react'
import { cartesian, type Curve, lines, points } from 'omai-render/charts'
import { type Figure } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  useParams,
  usePlayback,
  useTokens,
  useHeldRange,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { stampAlgorithm } from 'omai-engine/timeseries'
import { iterate } from 'omai-engine/trace'
import { selfJoin } from '../_shared/matrix-profile'
import { beats } from '../_shared/synthetic'

const N = 400
const M = 32
const PCTS = Array.from({ length: 100 }, (_, k) => k + 1)

/**
 * STAMP as an anytime algorithm. Rows of the distance matrix are processed in a random order; after each row every
 * entry of the profile is an upper bound on the exact value. The figure replays omai's STAMP one row per step.
 */
export function AnytimeConvergence() {
  const tk = useTokens()
  const { values, set } = useParams({ seed: 1 })
  const { seed } = values

  const run = useMemo(() => {
    const x = beats(N, seed, 0.05, [6]).x
    const exact = selfJoin(x, M).profile
    const n = exact.length
    // omai's STAMP, one row per step in the random order drawn from the run's seed; snapshot k is the profile after k rows.
    const snapshots = Array.from(iterate(stampAlgorithm(x, M, { batch: 1 }), { maxSteps: n, seed: seed + 7 }), (s) =>
      Float64Array.from(s.state.profile.P),
    )
    // After each row: the share of entries already exact, and the mean excess over the exact profile as a fraction of
    // the largest possible distance 2√m.
    const exactShare: number[] = [0]
    const excess: number[] = [Number.NaN]
    for (let k = 1; k <= n; k++) {
      const p = snapshots[k]
      let same = 0
      let s = 0
      for (let i = 0; i < n; i++) {
        if (p[i] - exact[i] < 1e-9) same++
        s += p[i] - exact[i]
      }
      exactShare.push(same / n)
      excess.push(s / n / (2 * Math.sqrt(M)))
    }
    const pct = Array.from({ length: n }, (_, k) => (100 * (k + 1)) / n)
    return { exact: Array.from(exact), idx: Array.from(exact, (_, i) => i), snapshots, exactShare, excess, n, pct }
  }, [seed])

  // One frame per processed row; a new series restarts at no rows.
  const playback = usePlayback(run.n + 1, { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [run, pause, seek])
  const rows = Math.min(playback.frame, run.n)
  const percent = (100 * rows) / run.n
  const approx = useMemo(() => Array.from(run.snapshots[rows]), [run, rows])
  const finite = approx.filter(Number.isFinite)
  const pRange = useHeldRange([0, Math.max(...run.exact, ...finite) * 1.05])
  const buildProfiles = useCallback(
    (fig: Figure) => {
      const curves: Curve[] = [
        { name: 'exact profile', x: run.idx, y: run.exact, colour: tk.muted, width: 1, opacity: 0.7 },
      ]
      if (rows > 0)
        curves.push({ name: `after ${Math.round(percent)}% of rows`, x: run.idx, y: approx, colour: tk.tab0, width: 2 })
      return cartesian([lines(curves)], {
        figure: fig,
        x: { label: 'subsequence start $i$', limits: [0, run.n - 1] },
        y: { label: '$P[i]$', limits: pRange },
      })
    },
    [run, rows, percent, approx, tk, pRange],
  )
  const buildCurves = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'share of entries exact',
              x: run.pct,
              y: run.exactShare.slice(1),
              colour: tk.tab1,
              width: 2,
            },
            {
              name: 'predicted, $1 - (1 - r)^2$',
              x: PCTS,
              y: PCTS.map((k) => 1 - (1 - k / 100) ** 2),
              colour: tk.muted,
              width: 1,
              opacity: 0.7,
              dash: 'dashed',
            },
            { name: 'mean excess / $2\\sqrt{m}$', x: run.pct, y: run.excess.slice(1), colour: tk.tab2, width: 2 },
          ]),
          ...(rows > 0
            ? [points([{ name: 'now', x: [percent], y: [run.exactShare[rows]], colour: tk.fg, size: 9 }])]
            : []),
        ],
        { figure: fig, x: { label: 'rows computed (%)', limits: [0, 100] }, y: { label: 'share', limits: [0, 1] } },
      ),
    [run, rows, percent, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="STAMP converges fast in random row order"
      caption={`A heartbeat-like series of ${N} samples with one abnormal beat, $m$ = ${M}. Top: the exact matrix profile (grey) and the anytime approximation (blue) after a share $r$ of distance-matrix rows, taken in random order; play to process the rows one at a time. Each processed row $i$ sets $P[i]$ exactly and lowers every other $P[j]$ to at most the distance to $i$, so the approximation is an upper bound that only falls. Bottom: the share of entries that are already exact (orange) follows $1 - (1 - r)^2$ (dashed grey), because entry $i$ is exact once row $i$ or the row of its nearest neighbour has been processed. The mean excess (green) falls faster than that share rises, because a near neighbour almost as close as the nearest one also brings $P[i]$ close.`}
      controls={
        <>
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={20} step={1} integer />
          <Player controller={playback} stamp={(k) => `${k} of ${run.n} rows`} />
        </>
      }
      playback={playback}
      readouts={[
        { label: 'rows computed', value: `${rows} of ${run.n}` },
        { label: 'entries exact', value: formatNumber(run.exactShare[rows]) },
        { label: 'predicted 1 − (1 − r)²', value: formatNumber(1 - (1 - percent / 100) ** 2) },
        { label: 'mean excess / 2√m', value: rows > 0 ? formatNumber(run.excess[rows]) : '∞' },
      ]}
    >
      <div className="space-y-4">
        <ResponsiveChart aspect={720 / 220} narrowAspect={1.8} build={buildProfiles} />
        <ResponsiveChart aspect={720 / 180} narrowAspect={2.2} build={buildCurves} />
      </div>
    </FigureFrame>
  )
}
