import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import { extentOf, type Figure, niceRange, padRange, type Range, unionRange } from 'omai-render/figure'
import { Controls, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { solveToeplitz } from 'omai-engine/numerics/linalg'
import { Generator, keyFromPath } from 'omai-engine/random'
import { lfilter } from 'omai-engine/signal'
import { freqz } from 'omai-engine/systems'
import { absComplex, toFlat } from 'omai-engine/tensor'

const N = 400
const SHOW = 120
const OMEGA_COUNT = 256

/** Decibels, 20 log₁₀ of a magnitude, floored at −200 dB so zeros stay finite. */
const db = (m: number) => Math.max(-200, 20 * Math.log10(Math.max(m, 1e-300)))

/** The stretch of samples shown, n = 200 to 319. */
const T = Array.from({ length: SHOW }, (_, n) => n + 200)

/**
 * FIR Wiener filter for an AR(1) signal in white noise. The taps solve R w = p with R the Toeplitz autocorrelation of
 * the noisy input and p its cross-correlation with the clean signal, both known in closed form for this model.
 */
export function WienerDenoising() {
  const { values, set } = useParams({ pole: 0.9, snr: 0, taps: 5, seed: 1 })
  const tokens = useTokens()

  const r = useMemo(() => {
    const a = values.pole
    const varS = 1 / (1 - a * a) // AR(1) driven by unit-variance white noise
    const varV = varS / 10 ** (values.snr / 10)
    // Signal and noise with fixed seeds, so sliders deform the same realisation.
    // One draw of 2N + 1 standard normals: the start, the N innovations, then the N noise samples.
    const z = toFlat(new Generator(keyFromPath(0, values.seed)).normal([2 * N + 1]))
    const s: number[] = []
    let prev = z[0] * Math.sqrt(varS)
    for (let n = 0; n < N; n++) {
      prev = a * prev + z[1 + n]
      s.push(prev)
    }
    const x = s.map((v, n) => v + Math.sqrt(varV) * z[1 + N + n])
    // Wiener–Hopf: r_x[k] = r_s[k] + σ_v² δ[k], p[k] = r_s[k] = σ_s² a^k.
    const M = values.taps
    const rs = Array.from({ length: M }, (_, k) => varS * a ** k)
    // R is symmetric Toeplitz with first column r_x[0..M−1].
    const column = rs.map((v, k) => (k === 0 ? v + varV : v))
    const w = toFlat(solveToeplitz(column, undefined, rs))
    const mse = varS - w.reduce((acc, wk, k) => acc + wk * rs[k], 0)
    const y = toFlat(lfilter(w, [1], x))
    const empirical = (e: number[]) => e.slice(M).reduce((acc, v) => acc + v * v, 0) / (N - M)
    // Noncausal Wiener gain S_s / (S_s + S_v), and the FIR filter's response.
    const h = freqz(w, [1], OMEGA_COUNT, { includeNyquist: true })
    const omega = toFlat(h.w)
    const magnitude = toFlat(absComplex(h.h))
    const ideal = omega.map((om) => {
      const ss = 1 / (1 + a * a - 2 * a * Math.cos(om))
      return ss / (ss + varV)
    })
    return {
      s,
      x,
      y,
      w,
      mse,
      varS,
      varV,
      empNoisy: empirical(x.map((v, n) => v - s[n])),
      empFiltered: empirical(y.map((v, n) => v - s[n])),
      omega,
      magnitude,
      ideal,
    }
  }, [values.pole, values.snr, values.taps, values.seed])

  const shown = useMemo(() => {
    const slice = (v: number[]) => T.map((n) => v[n])
    return { x: slice(r.x), s: slice(r.s), y: slice(r.y) }
  }, [r])
  // The time-series axes only grow.
  const nRange = useHeldRange(T)
  const ampRange = useHeldRange([...shown.x, ...shown.s, ...shown.y])

  const buildTime = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'noisy input x[n]', x: T, y: shown.x, colour: tokens.muted, width: 1, opacity: 0.7 },
            { name: 'clean signal s[n]', x: T, y: shown.s, colour: tokens.tab0, dash: 'dashed' },
            { name: 'Wiener output y[n]', x: T, y: shown.y, colour: tokens.tab1 },
          ]),
        ],
        { figure: fig, x: { label: 'n', limits: nRange }, y: { label: 'amplitude', limits: ampRange } },
      ),
    [shown, nRange, ampRange, tokens],
  )
  const buildResponse = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'noncausal Wiener gain',
              x: r.omega,
              y: r.ideal.map((v) => db(v)),
              colour: tokens.tab2,
              dash: 'dashed',
            },
            {
              name: `FIR Wiener filter, ${values.taps} taps`,
              x: r.omega,
              y: r.magnitude.map((v) => db(v)),
              colour: tokens.tab1,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'ω (rad/sample)', limits: [0, Math.PI] },
          y: { label: 'gain (dB)', limits: [-40, 5] },
        },
      ),
    [r, values.taps, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Wiener filtering an AR(1) signal in white noise"
      caption="The signal is s[n] = a s[n−1] + w[n] with unit-variance white w; the observation adds white noise at the chosen SNR. The FIR Wiener taps solve the Wiener–Hopf equations R w = p using the model's exact correlations. Left: a stretch of the clean, noisy and filtered signals. Right: the filter's magnitude response against the ideal noncausal gain S_s/(S_s + S_v), which passes frequencies where the signal dominates the noise. More taps, a stronger pole or a higher SNR all lower the error."
      controls={
        <Controls>
          <NumberField
            label="AR pole a"
            value={values.pole}
            onChange={(v) => set({ pole: v })}
            min={0}
            max={0.98}
            step={0.01}
          />
          <NumberField
            label="SNR (dB)"
            value={values.snr}
            onChange={(v) => set({ snr: v })}
            min={-10}
            max={20}
            integer
          />
          <NumberField
            label="filter taps M"
            value={values.taps}
            onChange={(v) => set({ taps: v })}
            min={1}
            max={20}
            integer
          />
          <NumberField label="seed" value={values.seed} onChange={(v) => set({ seed: v })} min={1} max={20} integer />
        </Controls>
      }
      readouts={[
        { label: 'σ_s², σ_v²', value: `${formatNumber(r.varS)}, ${formatNumber(r.varV)}` },
        { label: 'theoretical MSE', value: formatNumber(r.mse) },
        { label: 'empirical MSE, filtered', value: formatNumber(r.empFiltered) },
        { label: 'empirical MSE, unfiltered', value: formatNumber(r.empNoisy) },
        {
          label: 'w₀, w₁, w₂',
          value: r.w
            .slice(0, 3)
            .map((v) => formatNumber(v))
            .join(', '),
        },
      ]}
    >
      <div className="grid gap-4 lg:grid-cols-2">
        <ResponsiveChart aspect={1.2} narrowAspect={1.5} build={buildTime} />
        <ResponsiveChart aspect={1.2} narrowAspect={1.5} build={buildResponse} />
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
