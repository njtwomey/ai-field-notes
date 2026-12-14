import { useCallback, useMemo } from 'react'
import { cartesian, columns, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { lowPass, sampleTimes } from './winding'

/** Seconds of signal; every frequency on the 0.25 Hz grid completes a whole number of cycles in it. */
const DURATION = 4
const F_SHOWN = 20
const TIMES = sampleTimes(DURATION)
/** The wanted part: tones at 1 Hz and 2.5 Hz. */
const WANTED = TIMES.map((s) => Math.cos(2 * Math.PI * s) + 0.5 * Math.cos(2 * Math.PI * 2.5 * s))
const snap = (v: number) => Math.round(v * 4) / 4

/**
 * Filtering through the transform: a signal with an unwanted high tone, its transform at the DFT bins, a cutoff above
 * which the bins are set to zero, and the inverse transform of what is left.
 */
export function RemoveTheWhine() {
  const t = useTokens()
  const { values, set } = useParams({ cutoff: 8, whine: 12, loudness: 0.4 })
  const { cutoff, whine, loudness } = values

  const r = useMemo(() => {
    const recorded = WANTED.map((v, i) => v + loudness * Math.cos(2 * Math.PI * whine * TIMES[i]))
    const lp = lowPass(recorded, cutoff)
    const shown = lp.f.map((f) => f <= F_SHOWN)
    const pick = (keep: boolean) => {
      const idx = lp.f.map((_, k) => k).filter((k) => shown[k] && lp.kept[k] === keep)
      return { x: idx.map((k) => lp.f[k]), height: idx.map((k) => lp.magnitude[k]) }
    }
    const error = Math.max(...lp.filtered.map((v, i) => Math.abs(v - WANTED[i])))
    return { recorded, filtered: lp.filtered, kept: pick(true), removed: pick(false), error }
  }, [cutoff, whine, loudness])

  const buildSpectrum = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          columns([
            ...(r.kept.x.length ? [{ name: 'kept', ...r.kept, width: 0.2, colour: t.tab0 }] : []),
            ...(r.removed.x.length ? [{ name: 'removed', ...r.removed, width: 0.2, colour: t.muted }] : []),
          ]),
        ],
        {
          figure: fig,
          x: { label: 'frequency $f$ (Hz)', limits: [0, F_SHOWN] },
          y: { label: '$|\\hat g(f)|$', limits: [0, 2.2] },
        },
      ),
    [r, t],
  )

  const buildTime = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'recorded', x: TIMES, y: r.recorded, colour: t.muted, width: 1 },
            { name: 'after the cut', x: TIMES, y: r.filtered, colour: t.fg, width: 2 },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'time $t$ (s)', limits: [0, DURATION] },
          y: { label: '$g(t)$', limits: [-2.6, 2.6] },
        },
      ),
    [r, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Removing a whine"
      caption="A 4 s recording of tones at 1 Hz and 2.5 Hz plus a high whine. Top: the magnitude of its transform at the frequencies a 4 s discrete Fourier transform computes, every 0.25 Hz. Bars at or above the cutoff are set to zero (grey); the inverse transform of the rest gives the ink signal below, drawn over the recording (grey). Drag the vertical line to move the cutoff, or change the whine's frequency and loudness. It opens with the whine at 12 Hz, loudness 0.4, and the cutoff at 8 Hz: the three spikes have heights 2, 1 and 0.8, and the cleaned signal matches the whine-free one to rounding error. A cutoff above the whine keeps it; one below 2.5 Hz removes a wanted tone too."
      controls={
        <>
          <NumberField
            label="cutoff (Hz)"
            value={cutoff}
            onChange={(v) => set({ cutoff: v })}
            min={0.25}
            max={F_SHOWN}
            step={0.25}
          />
          <NumberField
            label="whine frequency (Hz)"
            value={whine}
            onChange={(v) => set({ whine: v })}
            min={4}
            max={F_SHOWN}
            step={0.25}
          />
          <NumberField
            label="whine loudness"
            value={loudness}
            onChange={(v) => set({ loudness: v })}
            min={0}
            max={1}
            step={0.05}
          />
        </>
      }
      readouts={[{ label: 'largest gap from the whine-free signal', value: formatNumber(r.error) }]}
    >
      <div className="flex flex-col gap-4">
        <ResponsiveChart
          aspect={720 / 240}
          narrowAspect={1.6}
          build={buildSpectrum}
          overlay={
            <DraggableLine
              colour={t.tab1}
              axis="x"
              value={cutoff}
              onChange={(v) => set({ cutoff: snap(v) })}
              min={0.25}
              max={F_SHOWN}
              step={0.25}
              label="cutoff"
            />
          }
        />
        <ResponsiveChart aspect={720 / 240} narrowAspect={1.6} build={buildTime} />
      </div>
    </FigureFrame>
  )
}
