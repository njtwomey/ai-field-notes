import { useCallback, useMemo, useState } from 'react'
import { cartesian, histogram, lines, type Layer, points } from 'omai-render/charts'
import { extentOf, type Figure, niceRange, padRange, type Range, unionRange } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, Select, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { convolve } from 'omai-engine/numerics/convolution'
import { idct as trigIdct } from 'omai-engine/numerics/fourier'
import { getWindow, lfilter } from 'omai-engine/signal'
import { toFlat } from 'omai-engine/tensor'
import { dct, magnitudeSpectrum, melFilterBank } from '../_shared/audio'

const FS = 16000
const N = 512
const BANDS = 26

/** Average adult male formant frequencies (Hz) for three vowels, after Peterson and Barney (1952). */
const VOWELS = {
  a: [730, 1090, 2440],
  i: [270, 2290, 3010],
  u: [300, 870, 2240],
} as const
type Vowel = keyof typeof VOWELS
const VOWEL_OPTIONS: { value: Vowel; label: string }[] = [
  { value: 'a', label: '/a/' },
  { value: 'i', label: '/i/' },
  { value: 'u', label: '/u/' },
]

function vowelFrame(vowel: Vowel, f0: number): number[] {
  let a = [1]
  for (const f of VOWELS[vowel]) {
    const r = Math.exp((-Math.PI * 90) / FS)
    const th = (2 * Math.PI * f) / FS
    // Multiply A(z) by the section 1 − 2r cos θ z⁻¹ + r² z⁻².
    a = toFlat(convolve(a, [1, -2 * r * Math.cos(th), r * r]))
  }
  const period = FS / f0
  const excitation = Array.from({ length: 3000 }, (_, n) =>
    Math.floor(n / period) !== Math.floor((n - 1) / period) ? 1 : 0,
  )
  const voiced = toFlat(lfilter([1], a, excitation)).slice(2000, 2000 + N)
  const w = toFlat(getWindow('hamming', N, false))
  return Array.from(voiced, (v, n) => v * w[n])
}

/** Inverse of the orthonormal DCT-II (the orthonormal DCT-III). */
const idct = (c: number[]): number[] => toFlat(trigIdct(c, 2, { norm: 'ortho' }))

/** Bars of width 0.8 centred on whole numbers: one bin around each, with empty gaps between them. */
const barBins = (ks: readonly number[]): number[] => ks.flatMap((k) => [k - 0.4, k + 0.4])

/** An axis range that grows with the data and never shrinks (restarting when `key` changes). */
function useHeld(values: readonly number[], key = ''): Range {
  const fit = niceRange(padRange(extentOf(values) ?? [0, 1], 0.04))
  const [held, setHeld] = useState({ key, range: fit })
  const next = held.key === key ? (unionRange([held.range, fit]) ?? fit) : fit
  if (held.key !== key || next[0] !== held.range[0] || next[1] !== held.range[1]) setHeld({ key, range: next })
  return next
}

/**
 * Log-mel energies of one voiced frame, their MFCCs (orthonormal DCT-II), and the log-mel curve rebuilt from only
 * the first C coefficients: the low-order cepstrum is a smooth description of the spectral envelope.
 */
export function MfccEnvelope() {
  const tk = useTokens()
  const { values, set } = useParams({ vowel: 'a' as Vowel, f0: 120, keep: 13 })

  const r = useMemo(() => {
    const frame = vowelFrame(values.vowel, values.f0)
    const mag = magnitudeSpectrum(frame, N)
    const bank = melFilterBank(BANDS, N, FS, 0, FS / 2, 'htk')
    const logMel = bank.filters.map((w) => Math.log(1e-10 + w.reduce((s, wk, k) => s + wk * mag[k] * mag[k], 0)))
    const mfcc = dct(logMel)
    const truncated = mfcc.map((c, k) => (k < values.keep ? c : 0))
    const rebuilt = idct(truncated)
    const error = Math.sqrt(logMel.reduce((s, v, i) => s + (v - rebuilt[i]) ** 2, 0) / BANDS)
    return { logMel, mfcc, rebuilt, error, centres: bank.edges.slice(1, -1) }
  }, [values.vowel, values.f0, values.keep])

  const idx = r.centres.map((_, m) => m + 1)
  const ks = r.mfcc.map((_, k) => k)
  const bandX = useHeld(idx)
  const bandY = useHeld([...r.logMel, ...r.rebuilt])
  const coefX = useHeld([-0.5, ks.length - 0.5])
  const coefY = useHeld([0, ...r.mfcc])

  const left = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'log-mel energies', x: idx, y: r.logMel, colour: tk.muted, width: 1, opacity: 0.7 }]),
          points([{ name: 'log-mel energies (points)', x: idx, y: r.logMel, colour: tk.tab0 }]),
          lines([{ name: `rebuilt from c₀…c${values.keep - 1}`, x: idx, y: r.rebuilt, colour: tk.tab1 }]),
        ],
        { figure: fig, x: { label: 'mel band', limits: bandX }, y: { label: 'log energy', limits: bandY } },
      ),
    [r, idx, values.keep, bandX, bandY, tk],
  )
  const right = useCallback(
    (fig: Figure) => {
      const kept = ks.slice(0, values.keep)
      const dropped = ks.slice(values.keep)
      const bars: Layer[] = [
        histogram(kept, {
          bins: barBins(kept),
          weights: r.mfcc.slice(0, values.keep),
          name: 'kept',
          colour: tk.tab1,
          opacity: 1,
        }),
      ]
      if (dropped.length > 0)
        bars.push(
          histogram(dropped, {
            bins: barBins(dropped),
            weights: r.mfcc.slice(values.keep),
            name: 'discarded',
            colour: tk.muted,
            opacity: 1,
          }),
        )
      return cartesian(bars, {
        figure: fig,
        x: { label: 'cepstral index k', limits: coefX },
        y: { label: 'c_k', limits: coefY },
      })
    },
    [r, ks, values.keep, coefX, coefY, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="MFCCs as a compact envelope"
      caption="One frame of a synthetic vowel through 26 mel bands. Left: the log-mel energies, and the curve rebuilt from only the first C cepstral coefficients by the inverse DCT. Right: the coefficients themselves. A dozen coefficients reproduce the formant envelope; the discarded high-order coefficients hold the fine detail, including harmonic ripple at low bands. Different vowels change the low-order coefficients most; changing f₀ barely moves them."
      controls={
        <>
          <Select label="vowel" value={values.vowel} options={VOWEL_OPTIONS} onChange={(v) => set({ vowel: v })} />
          <NumberField
            label="fundamental f₀ (Hz)"
            value={values.f0}
            onChange={(v) => set({ f0: v })}
            min={80}
            max={300}
            step={5}
            integer
          />
          <NumberField
            label="coefficients kept C"
            value={values.keep}
            onChange={(v) => set({ keep: v })}
            min={1}
            max={BANDS}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        {
          label: 'c₀, c₁, c₂',
          value: r.mfcc
            .slice(0, 3)
            .map((v) => formatNumber(v))
            .join(', '),
        },
        { label: 'rms rebuild error (log units)', value: formatNumber(r.error) },
      ]}
    >
      <div className="grid gap-4 lg:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={720 / 300} narrowAspect={1.2} build={left} />
        <ResponsiveChart className="min-w-0" aspect={720 / 300} narrowAspect={1.2} build={right} />
      </div>
    </FigureFrame>
  )
}
