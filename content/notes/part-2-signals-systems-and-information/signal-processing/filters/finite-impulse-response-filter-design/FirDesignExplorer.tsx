import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines, columns } from 'omai-render/charts'
import { extentOf, type Figure, niceRange, padRange, type Range, unionRange } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { db, firLowpass, response as freqz } from '../_shared/design'

type Win = 'rectangular' | 'hann' | 'hamming' | 'blackman' | 'kaiser'
const WINDOWS: { value: Win; label: string }[] = [
  { value: 'rectangular', label: 'rect' },
  { value: 'hann', label: 'Hann' },
  { value: 'hamming', label: 'Hamming' },
  { value: 'blackman', label: 'Blackman' },
  { value: 'kaiser', label: 'Kaiser' },
]

/**
 * An axis range that grows with the data and never shrinks (restarting when `key` changes): padded and rounded out to
 * nice ticks, or with `exact` the extent itself.
 */
function useHeld(values: readonly number[], key = '', exact = false): Range {
  const extent = extentOf(values) ?? [0, 1]
  const fit = exact ? extent : niceRange(padRange(extent, 0.04))
  const [held, setHeld] = useState({ key, range: fit })
  const next = held.key === key ? (unionRange([held.range, fit]) ?? fit) : fit
  if (held.key !== key || next[0] !== held.range[0] || next[1] !== held.range[1]) setHeld({ key, range: next })
  return next
}

/**
 * Window-method low-pass design: the ideal sinc response, truncated to M + 1 taps and multiplied by a window. Drag the
 * cutoff; the window sets the stopband level, the length sets the transition width.
 */
export function FirDesignExplorer() {
  const tk = useTokens()
  const { values, set } = useParams({ win: 'hamming' as Win, taps: 41, cutoff: 0.3, beta: 5.65 })

  const r = useMemo(() => {
    const h = firLowpass(
      values.taps,
      values.cutoff * Math.PI,
      values.win === 'kaiser' ? { kaiser: values.beta } : values.win,
    )
    const f = freqz(h, [1], 2048)
    const mag = f.magnitude
    // Peak stopband level: the largest gain beyond the first null above the cutoff.
    const i0 = f.omega.findIndex((w) => w >= values.cutoff * Math.PI)
    let j = i0
    while (j + 1 < mag.length && mag[j + 1] <= mag[j]) j++
    const stop = j + 1 < mag.length ? Math.max(...mag.slice(j)) : 0
    const atCutoff = mag[i0]
    return {
      h,
      x: f.omega.map((w) => w / Math.PI),
      y: mag.map((m) => db(m, -120)),
      stopDb: db(stop, -120),
      cutoffDb: db(atCutoff, -120),
      nullAt: f.omega[j] / Math.PI,
    }
  }, [values.cutoff, values.taps, values.beta, values.win])

  const taps = useMemo(() => r.h.map((_, n) => n), [r])
  // The taps fill 0..M; half a tap either side, not a padded range rounded out to a whole tick.
  const nRange = useHeld([-0.5, values.taps - 0.5], '', true)
  const hRange = useHeld([0, ...r.h])
  const snap = (v: number) => Number((Math.round(v / 0.005) * 0.005).toFixed(3))

  const response = useCallback(
    (fig: Figure) =>
      cartesian([lines([{ name: '$|H|$ (dB)', x: r.x, y: r.y, colour: tk.tab0 }])], {
        figure: fig,
        x: { label: '$\\omega / \\pi$', limits: [0, 1] },
        y: { label: 'magnitude (dB)', limits: [-120, 5] },
      }),
    [r, tk],
  )
  const impulse = useCallback(
    (fig: Figure) =>
      cartesian([columns([{ x: taps, height: r.h, width: 0.8, name: '$h[n]$', colour: tk.tab0, opacity: 1 }])], {
        figure: fig,
        x: { label: '$n$', limits: nRange },
        y: { label: '$h[n]$', limits: hRange },
      }),
    [r, taps, nRange, hRange, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Designing an FIR low-pass filter with a window"
      caption="The ideal low-pass impulse response is a sinc, infinitely long. The window method keeps $M + 1$ samples of it, centred, and multiplies them by a window. Drag the cutoff. The window fixes the stopband level almost regardless of length: about −21 dB for rectangular, −44 dB for Hann, −53 dB for Hamming, −75 dB for Blackman, and a $\beta$-controlled trade-off for Kaiser. The length sets the width of the transition band. The gain at the cutoff is always close to −6 dB, half amplitude."
      controls={
        <>
          <Select label="window" value={values.win} options={WINDOWS} onChange={(v) => set({ win: v })} />
          <NumberField
            label="taps $M + 1$"
            value={values.taps}
            onChange={(v) => set({ taps: v })}
            min={5}
            max={201}
            step={2}
            integer
            format={(v) => String(v)}
          />
          <NumberField
            label="cutoff $\omega_c$ ($\times\pi$)"
            value={values.cutoff}
            onChange={(v) => set({ cutoff: v })}
            min={0.05}
            max={0.9}
            step={0.005}
          />
          {values.win === 'kaiser' && (
            <NumberField
              label="Kaiser $\beta$"
              value={values.beta}
              onChange={(v) => set({ beta: v })}
              min={0}
              max={12}
              step={0.05}
            />
          )}
        </>
      }
      readouts={[
        { label: 'gain at cutoff', value: `${formatNumber(r.cutoffDb)} dB` },
        { label: 'peak stopband level', value: `${formatNumber(r.stopDb)} dB` },
        { label: 'first null ($\\times\\pi$)', value: formatNumber(r.nullAt) },
        { label: 'delay (samples)', value: (values.taps - 1) / 2 },
      ]}
    >
      <div className="flex flex-col gap-2">
        <ResponsiveChart
          aspect={720 / 300}
          narrowAspect={1.4}
          build={response}
          overlay={
            <DraggableLine
              colour={tk.tab1}
              axis="x"
              value={values.cutoff}
              onChange={(v) => set({ cutoff: snap(v) })}
              min={0.05}
              max={0.9}
              step={0.005}
              label="cutoff"
            />
          }
        />
        <ResponsiveChart aspect={720 / 180} narrowAspect={2.4} build={impulse} />
      </div>
    </FigureFrame>
  )
}
