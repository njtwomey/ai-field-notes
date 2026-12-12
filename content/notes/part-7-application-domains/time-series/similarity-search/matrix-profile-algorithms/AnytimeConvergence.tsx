import { useCallback, useMemo, useState } from 'react'
import { cartesian, type Curve, lines, points } from 'omai-render/charts'
import { type Figure, unionRange, type Range } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { stampAlgorithm } from 'omai-engine/timeseries'
import { iterate } from 'omai-engine/trace'
import { selfJoin } from '../_shared/matrix-profile'
import { beats } from '../_shared/synthetic'

const N = 400
const M = 32
const PCTS = Array.from({ length: 100 }, (_, k) => k + 1)

/** An axis range that only grows (aifn `hold: 'union'`). */
function useHeldRange(fit: Range): Range {
  const [held, setHeld] = useState<Range>(fit)
  const next = unionRange([held, fit]) ?? fit
  if (next[0] !== held[0] || next[1] !== held[1]) setHeld(next)
  return next
}

/**
 * STAMP as an anytime algorithm. Rows of the distance matrix are processed in a random order; after each row every
 * entry of the profile is an upper bound on the exact value. The figure replays omai's STAMP one row per step.
 */
export function AnytimeConvergence() {
  const tk = useTokens()
  const { values, set } = useParams({ percent: 5, seed: 1 })
  const { percent, seed } = values

  const run = useMemo(() => {
    const x = beats(N, seed, 0.05, [6]).x
    const exact = selfJoin(x, M).profile
    const n = exact.length
    // omai's STAMP, one row per step in the random order drawn from the run's seed; snapshot k is the profile after k rows.
    const snapshots = Array.from(iterate(stampAlgorithm(x, M, { batch: 1 }), { maxSteps: n, seed: seed + 7 }), (s) =>
      Float64Array.from(s.state.profile.P),
    )
    // After each percent of rows: the share of entries already exact, and the mean excess over the exact profile as a
    // fraction of the largest possible distance 2√m.
    const exactShare: number[] = [0]
    const excess: number[] = [Number.NaN]
    for (const pct of PCTS) {
      const p = snapshots[Math.round((pct / 100) * n)]
      let same = 0
      let s = 0
      for (let i = 0; i < n; i++) {
        if (p[i] - exact[i] < 1e-9) same++
        s += p[i] - exact[i]
      }
      exactShare.push(same / n)
      excess.push(s / n / (2 * Math.sqrt(M)))
    }
    return { exact: Array.from(exact), idx: Array.from(exact, (_, i) => i), snapshots, exactShare, excess, n }
  }, [seed])

  const rows = Math.round((percent / 100) * run.n)
  const approx = useMemo(() => Array.from(run.snapshots[rows]), [run, rows])
  const finite = approx.filter(Number.isFinite)
  const pRange = useHeldRange([0, Math.max(...run.exact, ...finite) * 1.05])
  const buildProfiles = useCallback(
    (fig: Figure) => {
      const curves: Curve[] = [{ name: 'exact profile', x: run.idx, y: run.exact, colour: tk.muted, width: 1, opacity: 0.7 }]
      if (rows > 0) curves.push({ name: `after ${percent}% of rows`, x: run.idx, y: approx, colour: tk.tab0, width: 2 })
      return cartesian([lines(curves)], {
        figure: fig,
        x: { label: 'subsequence start i', limits: [0, run.n - 1] },
        y: { label: 'P[i]', limits: pRange },
      })
    },
    [run, rows, percent, approx, tk, pRange],
  )
  const buildCurves = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'share of entries exact', x: PCTS, y: PCTS.map((k) => run.exactShare[k]), colour: tk.tab1, width: 2 },
            {
              name: 'predicted, 1 − (1 − r)²',
              x: PCTS,
              y: PCTS.map((k) => 1 - (1 - k / 100) ** 2),
              colour: tk.muted,
              width: 1,
              opacity: 0.7,
              dash: 'dashed',
            },
            { name: 'mean excess / 2√m', x: PCTS, y: PCTS.map((k) => run.excess[k]), colour: tk.tab2, width: 2 },
          ]),
          ...(rows > 0 ? [points([{ name: 'now', x: [percent], y: [run.exactShare[percent]], colour: tk.fg, size: 9 }])] : []),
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
      caption={`A heartbeat-like series of ${N} samples with one abnormal beat, m = ${M}. Top: the exact matrix profile (grey) and the anytime approximation after the given share r of distance-matrix rows, taken in random order. Each processed row i sets P[i] exactly and lowers every other P[j] to at most the distance to i, so the approximation is an upper bound that only falls. Bottom: the share of entries that are already exact follows 1 − (1 − r)², because entry i is exact once row i or the row of its nearest neighbour has been processed. The mean excess falls faster than that share rises, because a near neighbour almost as close as the nearest one also brings P[i] close.`}
      controls={
        <>
          <NumberField
            label="rows computed (%)"
            value={percent}
            onChange={(v) => set({ percent: v })}
            min={0}
            max={100}
            step={1}
            integer
            format={(v) => `${v}%`}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={20} step={1} integer />
        </>
      }
      readouts={[
        { label: 'rows computed', value: `${rows} of ${run.n}` },
        { label: 'entries exact', value: formatNumber(run.exactShare[percent]) },
        { label: 'predicted 1 − (1 − r)²', value: formatNumber(1 - (1 - percent / 100) ** 2) },
        { label: 'mean excess / 2√m', value: rows > 0 ? formatNumber(run.excess[percent]) : '∞' },
      ]}
    >
      <div className="space-y-4">
        <ResponsiveChart aspect={720 / 220} narrowAspect={1.8} build={buildProfiles} />
        <ResponsiveChart aspect={720 / 180} narrowAspect={2.2} build={buildCurves} />
      </div>
    </FigureFrame>
  )
}
