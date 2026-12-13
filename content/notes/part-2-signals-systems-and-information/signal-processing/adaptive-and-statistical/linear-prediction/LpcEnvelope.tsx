import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { Controls, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { convolve } from 'omai-engine/numerics/convolution'
import { rfft } from 'omai-engine/numerics/fourier'
import { audio, getWindow, levinsonDurbin, lfilter } from 'omai-engine/signal'
import { freqz } from 'omai-engine/systems'
import { absComplex, toFlat } from 'omai-engine/tensor'

const FS = 8000

/** Decibels, 20 log₁₀ of a magnitude, floored at −200 dB so zeros stay finite. */
const db = (m: number) => Math.max(-200, 20 * Math.log10(Math.max(m, 1e-300)))

/** |H(e^{iω})| of B(z)/A(z) at `count` frequencies ω from 0 to π inclusive. */
const responseMagnitude = (b: number[], a: number[], count: number) =>
  toFlat(absComplex(freqz(b, a, count, { includeNyquist: true }).h))
const N = 512
const FORMANTS: [number, number][] = [
  [700, 130],
  [1220, 70],
  [2600, 160],
]

/** Denominator A(z) of an all-pole filter with the given formant frequencies and bandwidths (Hz). */
function formantFilter(): number[] {
  let a = [1]
  for (const [f, b] of FORMANTS) {
    const r = Math.exp((-Math.PI * b) / FS)
    const theta = (2 * Math.PI * f) / FS
    // Multiply A(z) by the section 1 − 2r cos θ z⁻¹ + r² z⁻².
    a = toFlat(convolve(a, [1, -2 * r * Math.cos(theta), r * r]))
  }
  return a
}

/**
 * A vowel-like frame (an impulse train through three formant resonances) and its LPC spectral envelope
 * √E / |A(e^{iω})| from the Levinson–Durbin recursion, over the frame's windowed magnitude spectrum.
 */
export function LpcEnvelope() {
  const { values, set } = useParams({ order: 10, f0: 120 })
  const tokens = useTokens()

  const r = useMemo(() => {
    const a = formantFilter()
    const excitation = Array.from({ length: 3000 }, (_, n) => (n % Math.round(FS / values.f0) === 0 ? 1 : 0))
    const voiced = toFlat(lfilter([1], a, excitation)).slice(1000, 1000 + N)
    const w = toFlat(getWindow('hamming', N, false))
    const frame = voiced.map((v, n) => v * w[n])
    // Biased autocorrelation r[k] = (1/N) Σ x[n] x[n+k], k = 0..p, then the Levinson–Durbin recursion.
    const rx = Array.from(audio.autocorrelate(frame, values.order + 1), (v) => v / N)
    const model = levinsonDurbin(rx)
    const coeffs = toFlat(model.ar)
    const reflection = toFlat(model.reflection)
    const error = toFlat(model.sigma2)[0]
    // Prediction-error filter A(z) = 1 − Σ a_k z^{−k}; envelope gain chosen to match the frame's power.
    const errorFilter = [1, ...coeffs.map((c) => -c)]
    const nfft = 1024
    const spectrum = toFlat(absComplex(rfft(frame, nfft)))
    const freqs = Array.from({ length: nfft / 2 + 1 }, (_, k) => (k * FS) / nfft)
    const env = responseMagnitude([Math.sqrt(error * N)], errorFilter, nfft / 2 + 1)
    const truth = responseMagnitude([Math.sqrt(error * N)], a, nfft / 2 + 1)
    return {
      freqs,
      spectrum: spectrum.map(db),
      envelope: env.map(db),
      truth: truth.map(db),
      gain: 10 * Math.log10(rx[0] / error),
      stable: reflection.every((k) => Math.abs(k) < 1),
    }
  }, [values.order, values.f0])

  const top = Math.max(...r.spectrum)

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'frame spectrum $|X|$', x: r.freqs, y: r.spectrum, colour: tokens.muted, width: 1, opacity: 0.7 },
            { name: 'true formant envelope', x: r.freqs, y: r.truth, colour: tokens.tab2, dash: 'dashed' },
            { name: `LPC envelope, order ${values.order}`, x: r.freqs, y: r.envelope, colour: tokens.tab1 },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'frequency (Hz)', limits: [0, FS / 2] },
          y: { label: 'magnitude (dB)', limits: [top - 70, top + 10] },
        },
      ),
    [r, values.order, top, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The LPC spectral envelope"
      caption="A vowel-like frame: a pulse train at $f_0$ through resonances at 700, 1220 and 2600 Hz, Hamming-windowed. The order-$p$ predictor from the Levinson–Durbin recursion defines an all-pole envelope $\sqrt{E}/|A(e^{i\omega})|$ that traces the formants and ignores the harmonics. Three resonances need order 6; the prediction gain stops improving there. Very high orders start to fit individual harmonics, especially at high $f_0$."
      controls={
        <Controls>
          <NumberField
            label="predictor order $p$"
            value={values.order}
            onChange={(v) => set({ order: v })}
            min={1}
            max={24}
            integer
          />
          <NumberField
            label="fundamental $f_0$ (Hz)"
            value={values.f0}
            onChange={(v) => set({ f0: v })}
            min={80}
            max={300}
            step={5}
            integer
          />
        </Controls>
      }
      readouts={[
        { label: 'prediction gain $r[0]/E$', value: `${formatNumber(r.gain)} dB` },
        { label: 'all $|k_m| < 1$ (stable)', value: r.stable ? 'yes' : 'no' },
      ]}
    >
      <ResponsiveChart aspect={2.1} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
