import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { armaProcess } from 'omai-engine/datasets'
import { Generator, keyFromPath } from 'omai-engine/random'
import { sincInterpolate } from 'omai-engine/signal'
import { add, toFlat } from 'omai-engine/tensor'
import { ccf } from 'omai-engine/timeseries'

/** Samples per second of both devices, and samples per recording (12 s). */
const FS = 50
const N = 600
/** The shared source covers -3 s to 15 s, so that every time either device samples lies inside it. */
const SOURCE_T0 = -3
const SOURCE_N = 900
/** Largest offset searched, in samples (±1.5 s), and the length of the early and late windows (3 s). */
const MAX_LAG = 75
const WINDOW = 150
/** Panel height in pixels at the full width (720) and in a half-width column (350). */
const PANEL = 200

/** aifn's thin curve: one pixel wide, faded. */
const THIN = { width: 1, opacity: 0.45 }

const times = Array.from({ length: N }, (_, k) => k / FS)

/** The cross-correlation of two equal-length records, as a curve over offsets in seconds, and its peak. */
function correlate(a: number[], b: number[]) {
  // r(k) = corr(a_t, b_(t+k)) for k = -MAX_LAG..MAX_LAG: ccf gives lags 0..MAX_LAG of one series against the other.
  const ahead = Array.from(ccf(b, a, MAX_LAG, false))
  const behind = Array.from(ccf(a, b, MAX_LAG, false))
    .slice(1)
    .reverse()
  const r = [...behind, ...ahead]
  // A peak at lag k means b follows a by k samples; b sampling the source τ seconds later puts the peak at -τ fs.
  const offset = r.map((_, i) => -(i - MAX_LAG) / FS)
  let best = 0
  r.forEach((v, i) => {
    if (v > r[best]) best = i
  })
  return { offset, r, peak: offset[best], height: r[best] }
}

/**
 * Two devices record one source. Device B starts τ seconds later on the source's clock and its clock runs fast by a
 * drift δ, so its k-th sample is taken at true time τ + (k / fs)(1 + δ). Cross-correlation estimates the offset over
 * the whole record and in an early and a late window; the two window offsets give the drift.
 */
export function SyncByCrossCorrelation() {
  const tk = useTokens()
  const { values, set } = useParams({ drift: 0.5, noise: 0.4, seed: 1 })
  const { drift, noise, seed } = values
  // The true offset has a natural place on the correlation chart, so it is set by dragging there.
  const [tau, setTau] = useState(0.6)

  // The source and device A's clean record depend only on the seed; B is resampled on every drag.
  const recorded = useMemo(() => {
    const s = `temporal-synchronisation/${seed}`
    const source = toFlat(armaProcess(keyFromPath(0, s, 'source'), { ar: [0.9], n: SOURCE_N }).data.values)
    return { s, source, cleanA: sincInterpolate(source, FS, times, SOURCE_T0) }
  }, [seed])

  const view = useMemo(() => {
    const { s, source, cleanA } = recorded
    const delta = drift / 100
    const trueB = times.map((t) => tau + t * (1 + delta))
    const a = toFlat(add(cleanA, new Generator(keyFromPath(0, s, 'noise-a')).normal([N], 0, noise)))
    const b = toFlat(
      add(
        sincInterpolate(source, FS, trueB, SOURCE_T0),
        new Generator(keyFromPath(0, s, 'noise-b')).normal([N], 0, noise),
      ),
    )
    const whole = correlate(a, b)
    const early = correlate(a.slice(0, WINDOW), b.slice(0, WINDOW))
    const late = correlate(a.slice(N - WINDOW), b.slice(N - WINDOW))
    // Window centres on B's clock; the offset grows by δ per second of recording.
    const cEarly = WINDOW / 2 / FS
    const cLate = (N - WINDOW / 2) / FS
    const driftHat = (late.peak - early.peak) / (cLate - cEarly)
    const tauHat = early.peak - driftHat * cEarly
    const corrected = times.map((t) => tauHat + t * (1 + driftHat))
    return { a, b, whole, early, late, driftHat, tauHat, corrected }
  }, [recorded, tau, drift, noise])

  const buildRecorded = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'device A', x: times, y: view.a, colour: tk.tab0, ...THIN },
            { name: 'device B', x: times, y: view.b, colour: tk.tab1, ...THIN },
          ]),
        ],
        {
          figure: fig,
          title: 'As recorded',
          x: { label: 'time on its own clock (s)', limits: [0, 12] },
          y: { label: 'value', limits: [-5, 5] },
        },
      ),
    [view, tk],
  )
  const buildCorrelation = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'first 3 s', x: view.early.offset, y: view.early.r, colour: tk.tab2, ...THIN },
            { name: 'last 3 s', x: view.late.offset, y: view.late.r, colour: tk.tab3, ...THIN },
            { name: 'whole record', x: view.whole.offset, y: view.whole.r, colour: tk.fg, width: 2.5 },
          ]),
          points([{ name: 'peak', x: [view.whole.peak], y: [view.whole.height], colour: tk.tab1, size: 7 }]),
        ],
        {
          figure: fig,
          title: 'Cross-correlation',
          x: { label: 'offset of B (s)', limits: [-1.5, 1.5] },
          y: { label: 'correlation', limits: [-0.4, 1] },
        },
      ),
    [view, tk],
  )
  const buildCorrected = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'device A', x: times, y: view.a, colour: tk.tab0, ...THIN },
            { name: 'device B, corrected', x: view.corrected, y: view.b, colour: tk.tab1, ...THIN },
          ]),
        ],
        {
          figure: fig,
          title: 'B on corrected timestamps',
          x: { label: 'time on A’s clock (s)', limits: [0, 12] },
          y: { label: 'value', limits: [-5, 5] },
        },
      ),
    [view, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Finding an offset and a drift by cross-correlation"
      caption={`Two devices sample one source at ${FS} samples per second for 12 s. Device B starts later by the true offset τ and its clock runs fast by the drift. Top: each record against its own clock; the two do not line up. Bottom left: the cross-correlation of the whole records (thick) and of the first and last 3 s (thin); each peak marks an offset estimate. Drag the dashed line to set the true offset. With drift, the early and late peaks separate, and the whole-record peak sits at the offset in the middle of the recording and flattens. Bottom right: B's samples placed at the corrected times τ̂ + t(1 + δ̂) from the two window estimates, now on top of A. Real clocks drift by tens of parts per million, not per cent; the drift here is exaggerated so that 12 s show it. Estimates move in steps of one sample (0.02 s), so the drift estimate moves in steps of about 0.2%.`}
      controls={
        <>
          <NumberField
            label="clock drift of B (%)"
            value={drift}
            onChange={(v) => set({ drift: v })}
            min={0}
            max={2}
            step={0.05}
          />
          <NumberField
            label="sensor noise sd"
            value={noise}
            onChange={(v) => set({ noise: v })}
            min={0}
            max={1.5}
            step={0.05}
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
        { label: 'true offset τ', value: `${formatNumber(tau)} s` },
        { label: 'whole-record peak', value: `${formatNumber(view.whole.peak)} s` },
        {
          label: 'early, late window peaks',
          value: `${formatNumber(view.early.peak)} s, ${formatNumber(view.late.peak)} s`,
        },
        { label: 'estimated drift δ̂', value: `${formatNumber(100 * view.driftHat)}%` },
        { label: 'peak correlation', value: formatNumber(view.whole.height) },
      ]}
    >
      <ResponsiveChart aspect={720 / PANEL} narrowAspect={350 / PANEL} build={buildRecorded} />
      <div className="mt-4 grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          aspect={720 / PANEL}
          narrowAspect={350 / PANEL}
          build={buildCorrelation}
          overlay={
            <DraggableLine
              axis="x"
              value={tau}
              onChange={(x) => setTau(Math.max(-1.2, Math.min(1.2, Math.round(x * 100) / 100)))}
              min={-1.2}
              max={1.2}
              step={0.01}
              label="true offset τ"
            />
          }
        />
        <ResponsiveChart className="min-w-0" aspect={720 / PANEL} narrowAspect={350 / PANEL} build={buildCorrected} />
      </div>
    </FigureFrame>
  )
}
