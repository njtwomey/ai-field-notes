import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import { extentOf, type Figure, niceRange, padRange, type Range, unionRange } from 'omai-render/figure'
import { Controls, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { convolve } from 'omai-engine/numerics/convolution'
import { fft, ifft } from 'omai-engine/numerics/fourier'
import { getWindow, lfilter } from 'omai-engine/signal'
import { absComplex, real, toFlat } from 'omai-engine/tensor'

const FS = 16000
const N = 1024
const FORMANTS: [number, number][] = [
  [600, 100],
  [1400, 120],
  [2800, 200],
]

function formantPolynomial(): number[] {
  let a = [1]
  for (const [f, b] of FORMANTS) {
    const r = Math.exp((-Math.PI * b) / FS)
    const th = (2 * Math.PI * f) / FS
    // Multiply A(z) by the section 1 − 2r cos θ z⁻¹ + r² z⁻².
    a = toFlat(convolve(a, [1, -2 * r * Math.cos(th), r * r]))
  }
  return a
}

/**
 * Real cepstrum c[q] = IDFT(log|X[k]|) of a voiced frame. The source's harmonics give a peak at the pitch period;
 * keeping only low quefrencies (liftering) recovers the smooth vocal-tract envelope.
 */
export function CepstralPitch() {
  const { values, set } = useParams({ f0: 200, lifter: 30 })
  const tokens = useTokens()

  const r = useMemo(() => {
    const period = FS / values.f0
    const excitation = Array.from({ length: 4000 }, (_, n) =>
      Math.floor(n / period) !== Math.floor((n - 1) / period) ? 1 : 0,
    )
    const voiced = toFlat(lfilter([1], formantPolynomial(), excitation)).slice(2000, 2000 + N)
    const w = toFlat(getWindow('hann', N))
    const X = fft(voiced.map((v, n) => v * w[n]))
    const logMag = toFlat(absComplex(X)).map((m) => Math.log(m + 1e-9))
    const c = toFlat(real(ifft(logMag)))
    // Pitch search over quefrencies 2.5–12.5 ms (80–400 Hz).
    const lo = Math.round(0.0025 * FS)
    const hi = Math.round(0.0125 * FS)
    let peak = lo
    for (let q = lo; q <= hi; q++) if (c[q] > c[peak]) peak = q
    // Lifter: keep quefrencies below L (and their mirror), transform back to a smoothed log spectrum.
    const kept = Array.from(c, (v, q) => (q < values.lifter || q > N - values.lifter ? v : 0))
    const smooth = toFlat(real(fft(kept)))
    const half = N / 2 + 1
    const toDb = 20 / Math.LN10
    return {
      freqs: Array.from({ length: half }, (_, k) => (k * FS) / N),
      logDb: logMag.slice(0, half).map((v) => v * toDb),
      smoothDb: Array.from(smooth.slice(0, half), (v) => v * toDb),
      quefrency: Array.from({ length: hi + 20 }, (_, q) => (1000 * q) / FS),
      cep: Array.from(c.slice(0, hi + 20)),
      peak,
    }
  }, [values.f0, values.lifter])

  const cepX = useMemo(() => r.quefrency.slice(1), [r])
  const cepY = useMemo(() => r.cep.slice(1), [r])
  // Every axis but the frequency axis only grows.
  const dbRange = useHeldRange([...r.logDb, ...r.smoothDb])
  const qRange = useHeldRange(cepX)
  const cRange = useHeldRange(cepY)

  const buildSpectrum = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'log |X| (dB)', x: r.freqs, y: r.logDb, colour: tokens.muted, width: 1, opacity: 0.7 },
            { name: `liftered, L = ${values.lifter}`, x: r.freqs, y: r.smoothDb, colour: tokens.tab1 },
          ]),
        ],
        { figure: fig, x: { label: 'frequency (Hz)', limits: [0, FS / 2] }, y: { label: 'dB', limits: dbRange } },
      ),
    [r, values.lifter, dbRange, tokens],
  )
  const buildCepstrum = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'real cepstrum c[q]', x: cepX, y: cepY, colour: tokens.tab0 }]),
          points([{ name: 'pitch peak', x: [(1000 * r.peak) / FS], y: [r.cep[r.peak]], colour: tokens.fg }]),
        ],
        { figure: fig, x: { label: 'quefrency (ms)', limits: qRange }, y: { label: 'c[q]', limits: cRange } },
      ),
    [r, cepX, cepY, qRange, cRange, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Pitch and envelope from the cepstrum"
      caption="A voiced frame: a pulse train at f₀ through three formant resonances. Left: its log spectrum, harmonics riding on the formant envelope, and the envelope recovered by keeping only quefrencies below L. Right: the real cepstrum. The harmonics' regular spacing f₀ in frequency becomes a peak at quefrency 1/f₀ in the cepstrum; low quefrencies hold the slowly varying envelope. Too large an L lets the harmonic ripple back in."
      controls={
        <Controls>
          <NumberField
            label="fundamental f₀ (Hz)"
            value={values.f0}
            onChange={(v) => set({ f0: v })}
            min={80}
            max={400}
            step={5}
            integer
          />
          <NumberField
            label="lifter cut-off L (samples)"
            value={values.lifter}
            onChange={(v) => set({ lifter: v })}
            min={5}
            max={120}
            integer
          />
        </Controls>
      }
      readouts={[
        { label: 'true period', value: `${formatNumber(1000 / values.f0)} ms` },
        { label: 'cepstral peak', value: `${formatNumber((1000 * r.peak) / FS)} ms` },
        { label: 'estimated f₀', value: `${formatNumber(FS / r.peak)} Hz` },
      ]}
    >
      <div className="grid gap-4 lg:grid-cols-2">
        <ResponsiveChart aspect={1.2} narrowAspect={1.5} build={buildSpectrum} />
        <ResponsiveChart aspect={1.2} narrowAspect={1.5} build={buildCepstrum} />
      </div>
    </FigureFrame>
  )
}

/** An axis range that only grows: the union of every data range seen so far, made nice. */
function useHeldRange(values: readonly number[]): Range {
  const fit = niceRange(padRange(extentOf(values.filter(Number.isFinite)) ?? [0, 1], 0.04))
  const [held, setHeld] = useState<Range>(fit)
  const next = unionRange([held, fit]) ?? fit
  if (next[0] !== held[0] || next[1] !== held[1]) setHeld(next)
  return next
}
