import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, Toggle, useParams, useTokens } from 'omai-render/react'
import { convolve } from 'omai-engine/numerics/convolution'
import { rfft } from 'omai-engine/numerics/fourier'
import { alias, firwin, getWindow } from 'omai-engine/signal'
import { absComplex, toFlat } from 'omai-engine/tensor'

/** Decibels, 20 log₁₀ of a magnitude, floored so zeros stay finite. */
const db = (magnitude: number, floor: number) => Math.max(floor, 20 * Math.log10(Math.max(magnitude, 1e-300)))

const N = 2048
const NFFT = 4096
// Ten tones at ω/π = 0.05, 0.15, …, 0.95 with amplitudes falling from 1 to 0.1, so each can be told apart after folding.
const TONES = Array.from({ length: 10 }, (_, j) => ({ w: (0.05 + 0.1 * j) * Math.PI, a: 1 - 0.1 * j }))
const TAPS = 121

const signal = (() => {
  const x = new Float64Array(N)
  for (let n = 0; n < N; n++) for (const { w, a } of TONES) x[n] += a * Math.cos(w * n + 0.3 * a)
  return x
})()

/** Blackman-windowed sinc lowpass with cutoff ω_c (rad/sample) and unit DC gain (firwin takes ω_c/π). */
const lowpass = (cutoff: number) => firwin(TAPS, cutoff / Math.PI, { window: 'blackman' })

/** One-sided spectrum in dB (Hann window), against ω/π of the sequence's own rate. */
function spectrumDb(x: ArrayLike<number>): { x: number[]; y: number[] } {
  const w = toFlat(getWindow('hann', x.length, true))
  const xw = Float64Array.from(x, (v, i) => v * w[i])
  const mag = toFlat(absComplex(rfft(xw, NFFT)))
  const scale = x.length / 4 // a unit-amplitude tone peaks at N/4 through a Hann window
  return { x: Array.from(mag, (_, k) => (2 * k) / NFFT), y: Array.from(mag, (m) => db(m / scale, -80)) }
}

/**
 * Downsampling by M folds the spectrum: every tone above π/M reappears at a new frequency after compression. An
 * anti-aliasing lowpass before the downsampler removes those tones instead of letting them fold.
 */
export function DownsamplingSpectrum() {
  const tk = useTokens()
  const { values, set } = useParams({ factor: 3, filtered: false as boolean })
  const M = values.factor

  const r = useMemo(() => {
    let x: ArrayLike<number> = signal
    if (values.filtered && M > 1) {
      // The centred part of the full convolution, so the filter's delay of (TAPS − 1)/2 samples is removed.
      x = toFlat(convolve(signal, lowpass(Math.PI / M), 'same'))
    }
    const y = Array.from({ length: Math.floor(N / M) }, (_, n) => x[n * M])
    // Where each tone lands after downsampling: Mω folded into [0, π], as ω/π (a sampling rate of 2 in these units).
    const landed = alias(
      TONES.map(({ w }) => (M * w) / Math.PI),
      2,
    )
    return { input: spectrumDb(x), output: spectrumDb(y), landed }
  }, [M, values.filtered])

  const aliased = TONES.filter(({ w }) => w > Math.PI / M).length
  const before = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: values.filtered ? 'after anti-aliasing filter' : 'input $x[n]$', ...r.input, colour: tk.tab0 },
          ]),
        ],
        {
          figure: fig,
          x: { label: '$\\omega/\\pi$ (input rate)', limits: [0, 1] },
          y: { label: 'dB', limits: [-80, 5] },
        },
      ),
    [r, values.filtered, tk],
  )
  const after = useCallback(
    (fig: Figure) =>
      cartesian([lines([{ name: `$y[n] = x[${M}n]$`, ...r.output, colour: tk.tab1 }])], {
        figure: fig,
        x: { label: '$\\omega/\\pi$ (output rate)', limits: [0, 1] },
        y: { label: 'dB', limits: [-80, 5] },
      }),
    [r, M, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Downsampling folds the spectrum"
      caption="The input is ten tones at $\omega/\pi = 0.05, 0.15, \ldots, 0.95$, with amplitudes falling from 1 to 0.1. Keeping every $M$-th sample stretches the band $[0, \pi/M]$ across the whole output band, and every tone above $\pi/M$ folds back onto a new frequency: a tone at $\omega$ lands at $M\omega$ reduced into $[0, \pi]$. Switch on the anti-aliasing filter, a lowpass with cutoff $\pi/M$ before the downsampler, and the high tones are removed instead of folded."
      controls={
        <>
          <NumberField
            label="downsampling factor $M$"
            value={values.factor}
            onChange={(v) => set({ factor: v })}
            min={1}
            max={6}
            step={1}
            integer
            format={(v) => String(v)}
          />
          <Toggle
            label="anti-aliasing lowpass before $\downarrow M$"
            value={values.filtered}
            onChange={(v) => set({ filtered: v })}
          />
        </>
      }
      readouts={[
        { label: 'output Nyquist, in input units', value: `π/${M}` },
        { label: 'tones above $\\pi/M$', value: `${aliased} of ${TONES.length}` },
        {
          label: 'where the tones land ($\\omega/\\pi$ of the output)',
          value: r.landed.map((v) => v.toFixed(2)).join(', '),
        },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <div className="min-w-0 space-y-1">
          <div className="text-center text-xs text-muted-foreground">before downsampling</div>
          <ResponsiveChart aspect={720 / 280} narrowAspect={1.25} build={before} />
        </div>
        <div className="min-w-0 space-y-1">
          <div className="text-center text-xs text-muted-foreground">after downsampling by {M}</div>
          <ResponsiveChart aspect={720 / 280} narrowAspect={1.25} build={after} />
        </div>
      </div>
    </FigureFrame>
  )
}
