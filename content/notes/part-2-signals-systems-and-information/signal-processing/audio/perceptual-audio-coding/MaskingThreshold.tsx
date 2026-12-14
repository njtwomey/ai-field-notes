import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { audio } from 'omai-engine/signal'
import { toFlat } from 'omai-engine/tensor'

/** Zwicker's Bark scale: 13 atan(0.00076 f) + 3.5 atan((f / 7500)²). */
const bark = (f: number[]) => toFlat(audio.hzToBark(f, 'zwicker'))

const FREQS = Array.from({ length: 400 }, (_, i) => 20 * 1000 ** (i / 399)) // 20 Hz to 20 kHz, log-spaced
const LOG_F = FREQS.map((f) => Math.log10(f))
const BARK = bark(FREQS)
/** Threshold in quiet, dB SPL (Terhardt's approximation). */
const QUIET = Array.from(audio.absoluteThreshold(FREQS))

/**
 * The masking threshold of one or two tones: each tone's level, spread over neighbouring critical bands and lowered by
 * a masking offset, combined with the threshold in quiet. Components below the curve are inaudible, so the quantisation
 * noise of a perceptual coder can be shaped to stay under it.
 */
export function MaskingThreshold() {
  const tk = useTokens()
  const { values, set } = useParams({ f1: 1000, l1: 70, f2: 4000, l2: 0, offset: 10 })

  const r = useMemo(() => {
    const maskers = [
      [values.f1, values.l1],
      [values.f2, values.l2],
    ].filter(([, l]) => l > 0)
    // Powers add: combine the thresholds in the power domain, then return to dB.
    const power = QUIET.map((q) => 10 ** (q / 10))
    for (const [fm, lm] of maskers) {
      // Schroeder's spreading function, dB, of the Bark distance from the masker.
      const zm = bark([fm])[0] ?? 0
      const spread = audio.spreadingFunction(BARK.map((z) => z - zm))
      spread.forEach((s, i) => {
        power[i] = (power[i] ?? 0) + 10 ** ((lm + s - values.offset) / 10)
      })
    }
    const threshold = power.map((p) => 10 * Math.log10(p))
    return { threshold, maskers }
  }, [values.f1, values.l1, values.f2, values.l2, values.offset])

  const smr = values.l1 - r.threshold[FREQS.findIndex((f) => f >= values.f1)]

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'threshold in quiet', x: LOG_F, y: QUIET, dash: 'dashed', colour: tk.tab2 },
            { name: 'global masking threshold', x: LOG_F, y: r.threshold, colour: tk.tab1 },
          ]),
          ...(r.maskers.length > 0
            ? [
                points([
                  {
                    name: 'masking tones',
                    x: r.maskers.map(([f]) => Math.log10(f)),
                    y: r.maskers.map(([, l]) => l),
                    colour: tk.fg,
                    size: 9,
                  },
                ]),
              ]
            : []),
        ],
        {
          figure: fig,
          x: { label: 'log₁₀ frequency (Hz)', limits: [Math.log10(20), Math.log10(20000)] },
          y: { label: 'dB SPL', limits: [-10, 100] },
        },
      ),
    [r, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Simultaneous masking"
      caption="The threshold in quiet (dashed) and the global masking threshold (solid) with one or two masking tones. Each tone raises the threshold near it, spread over neighbouring critical bands with Schroeder's spreading function in Bark and lowered by a masking offset. The spread is asymmetric: masking reaches much further towards high frequencies than towards low ones. Any component, including quantisation noise, below the solid curve is inaudible. The horizontal axis is $\log_{10}$ of frequency in Hz."
      controls={
        <>
          <NumberField
            label="tone 1 frequency (Hz)"
            value={values.f1}
            onChange={(v) => set({ f1: v })}
            min={100}
            max={8000}
            step={10}
            integer
          />
          <NumberField
            label="tone 1 level (dB SPL)"
            value={values.l1}
            onChange={(v) => set({ l1: v })}
            min={20}
            max={90}
            step={1}
            integer
          />
          <NumberField
            label="tone 2 frequency (Hz)"
            value={values.f2}
            onChange={(v) => set({ f2: v })}
            min={100}
            max={12000}
            step={10}
            integer
          />
          <NumberField
            label="tone 2 level (dB SPL, 0 = off)"
            value={values.l2}
            onChange={(v) => set({ l2: v })}
            min={0}
            max={90}
            step={1}
            integer
          />
          <NumberField
            label="masking offset (dB)"
            value={values.offset}
            onChange={(v) => set({ offset: v })}
            min={0}
            max={25}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'tone 1 at', value: `${formatNumber(bark([values.f1])[0] ?? NaN)} Bark` },
        { label: 'signal-to-mask ratio at tone 1', value: `${formatNumber(smr)} dB` },
        { label: 'bits for noise below mask ≈ SMR / 6.02', value: formatNumber(Math.max(0, smr / 6.02)) },
      ]}
    >
      <ResponsiveChart aspect={720 / 320} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
