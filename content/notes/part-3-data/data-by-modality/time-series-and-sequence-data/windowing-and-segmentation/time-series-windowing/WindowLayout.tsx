import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { Generator, keyFromPath } from 'omai-engine/random'
import { lfilter, lfiltic } from 'omai-engine/signal'
import { toFlat } from 'omai-engine/tensor'

const N = 300
const CHANGEPOINTS = [70, 125, 205, 240]
const ROWS = 6
/** The AR(1) coefficient of each activity: a slowly wandering one (label 0) and a rapidly alternating one (label 1). */
const REGIMES = [0.9, -0.7]
/** Steps simulated in the first regime and discarded, so the series starts in its stationary state. */
const BURN = 200

type Seg = { from: [number, number]; to: [number, number] }

/** Segments as one curve, broken (NaN) between segments. */
const segmentCurve = (segs: Seg[]) => ({
  x: segs.flatMap((s) => [s.from[0], s.to[0], NaN]),
  y: segs.flatMap((s) => [s.from[1], s.to[1], NaN]),
})

/**
 * An AR(1) series whose coefficient switches between the two regimes at each changepoint: each segment is the
 * recursion x_t = a x_(t-1) + e_t run by lfilter, started from the last value of the segment before it.
 */
function switchingAr(seed: number): { x: number[]; regime: number[] } {
  const e = toFlat(new Generator(keyFromPath(0, 'windows', seed)).normal([N + BURN]))
  const starts = [0, ...CHANGEPOINTS]
  const x: number[] = []
  const regime: number[] = []
  starts.forEach((start, j) => {
    const end = starts[j + 1] ?? N
    const a = [1, -REGIMES[j % 2]]
    const previous = x.length > 0 ? x[x.length - 1] : 0
    const piece = lfilter([1], a, e.slice(j === 0 ? 0 : start + BURN, end + BURN), { zi: lfiltic([1], a, [previous]) })
    x.push(...toFlat(piece.y))
    regime.push(...Array<number>(end - start).fill(j % 2))
  })
  return { x: x.slice(BURN), regime }
}

/** Sliding windows over a labelled series: the windows that straddle a change of label have no single label. */
export function WindowLayout() {
  const { values, set } = useParams({ length: 40, stride: 20, seed: 1 })
  const { length, stride, seed } = values
  const series = useMemo(() => {
    const { x, regime } = switchingAr(seed)
    const t = x.map((_, i) => i)
    // One curve per label, broken (NaN) where the other label holds, so the colour shows the label.
    const part = (k: number) => x.map((v, i) => (regime[i] === k || regime[i - 1] === k ? v : NaN))
    return { t, x, regime, slow: part(0), fast: part(1) }
  }, [seed])
  const windows = useMemo(() => {
    const pure: Seg[][] = [[], []]
    const mixed: Seg[] = []
    let count = 0
    for (let start = 0; start + length <= N; start += stride) {
      const labels = new Set(series.regime.slice(start, start + length))
      const row = ROWS - (count % ROWS)
      const seg: Seg = { from: [start, row], to: [start + length - 1, row] }
      if (labels.size > 1) mixed.push(seg)
      else pure[[...labels][0]].push(seg)
      count++
    }
    return { pure, mixed, count }
  }, [series, length, stride])
  const overlap = Math.max(0, 1 - stride / length)
  const tk = useTokens()
  const buildSeries = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'slow activity', x: series.t, y: series.slow, colour: tk.tab0 },
            { name: 'fast activity', x: series.t, y: series.fast, colour: tk.tab1 },
          ]),
        ],
        { figure: fig, title: 'series and its labels', x: { label: 'time step t', limits: [0, N] }, y: { label: 'x' } },
      ),
    [series, tk],
  )
  const buildWindows = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            ...(windows.pure[0].length > 0
              ? [{ name: 'slow windows', ...segmentCurve(windows.pure[0]), colour: tk.tab0, width: 4 }]
              : []),
            ...(windows.pure[1].length > 0
              ? [{ name: 'fast windows', ...segmentCurve(windows.pure[1]), colour: tk.tab1, width: 4 }]
              : []),
            ...(windows.mixed.length > 0
              ? [{ name: 'mixed windows', ...segmentCurve(windows.mixed), colour: tk.muted, width: 4 }]
              : []),
          ]),
        ],
        {
          figure: fig,
          title: 'windows',
          x: { label: 'time step t', limits: [0, N] },
          y: { label: 'window', limits: [0, ROWS + 1] },
        },
      ),
    [windows, tk],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Sliding windows over a labelled series"
      caption={`Top: a series that switches between a slowly wandering activity and a rapidly alternating one at ${CHANGEPOINTS.length} labelled changes. Bottom: the windows, staggered over ${ROWS} rows so that overlapping ones can be told apart. A window inside one activity takes that activity's colour; a window that straddles a change, in grey, has no single label. Drag the end of the first window to set its length L and the start of the second to set the stride s. Longer windows give more context per example and more mixed windows; a stride shorter than the length makes neighbouring windows share samples.`}
      controls={
        <>
          <NumberField
            label="window length L"
            value={length}
            onChange={(v) => set({ length: v })}
            min={4}
            max={150}
            integer
            ladder={[20, 40, 80]}
            slider={false}
          />
          <NumberField
            label="stride s"
            value={stride}
            onChange={(v) => set({ stride: v })}
            min={1}
            max={150}
            integer
            ladder={[5, 20, 40]}
            slider={false}
          />
          <NumberField
            label="seed"
            value={seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={999}
            integer
            slider={false}
          />
        </>
      }
      readouts={[
        { label: 'windows', value: String(windows.count) },
        {
          label: 'mixed windows',
          value: `${windows.mixed.length} (${Math.round((100 * windows.mixed.length) / Math.max(1, windows.count))}%)`,
        },
        { label: 'overlap between neighbours', value: `${Math.round(100 * overlap)}%` },
      ]}
    >
      <div className="flex flex-col gap-2">
        <ResponsiveChart aspect={720 / 180} narrowAspect={350 / 180} build={buildSeries} />
        <ResponsiveChart
          aspect={720 / 200}
          narrowAspect={350 / 200}
          build={buildWindows}
          overlay={
            <>
              <DraggableLine
                axis="x"
                value={length}
                onChange={(x) => set({ length: Math.max(4, Math.min(150, Math.round(x))) })}
                min={4}
                max={150}
                step={1}
                label="L"
              />
              <DraggableLine
                axis="x"
                value={stride}
                onChange={(x) => set({ stride: Math.max(1, Math.min(150, Math.round(x))) })}
                min={1}
                max={150}
                step={1}
                label="s"
              />
            </>
          }
        />
      </div>
    </FigureFrame>
  )
}
