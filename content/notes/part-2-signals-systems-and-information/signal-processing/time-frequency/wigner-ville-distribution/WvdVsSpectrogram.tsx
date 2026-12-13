import { useCallback, useMemo } from 'react'
import palette from '@design/palette.json'
import { cartesian, heatmap } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, ResponsiveChart, useColourMode, useParams, Choice } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { analytic, chirp, db, spectrogram, wignerVille } from '../_shared/tf'

type SignalName = 'chirp' | 'tones' | 'both'

const SIGNALS: { value: SignalName; label: string }[] = [
  { value: 'chirp', label: 'linear chirp' },
  { value: 'tones', label: 'two tones' },
  { value: 'both', label: 'chirp + tone' },
]

const N = 128
const AXES = { x: { label: 'time (samples)' }, y: { label: 'frequency (cycles/sample)' } }
const WINDOW = 32
const FLOOR = 50

/** Test signals in cycles per sample (f_s = 1), all below 0.5. */
function makeSignal(name: SignalName): Float64Array {
  if (name === 'chirp') return chirp(N, 1, 0.05, 0.42)
  const x = new Float64Array(N)
  if (name === 'tones') {
    for (let n = 0; n < N; n++) x[n] = Math.cos(2 * Math.PI * 0.12 * n) + Math.cos(2 * Math.PI * 0.32 * n)
    return x
  }
  const c = chirp(N, 1, 0.05, 0.25)
  for (let n = 0; n < N; n++) x[n] = c[n] + Math.cos(2 * Math.PI * 0.38 * n)
  return x
}

/**
 * The Wigner–Ville distribution concentrates a linear chirp on its instantaneous-frequency line, where a spectrogram
 * smears it over the window's bandwidth. With two components it adds oscillating cross-terms midway between them.
 */
export function WvdVsSpectrogram() {
  const mode = useColourMode()
  const { values, set } = useParams({ signal: 'chirp' as SignalName })

  const r = useMemo(() => {
    const x = makeSignal(values.signal)
    // Wigner–Ville of the analytic signal: rows are time, columns frequency k/(2N) cycles per sample.
    const wvd = wignerVille(analytic(x))
    const maxAbs = Math.max(...wvd.map((row) => Math.max(...row.map(Math.abs))))
    const freqs = Array.from({ length: N }, (_, k) => k / (2 * N))
    const times = Array.from({ length: N }, (_, n) => n)
    const zW = freqs.map((_, k) => times.map((n) => wvd[n][k] / maxAbs))
    let minW = 0
    for (const row of zW) for (const v of row) minW = Math.min(minW, v)
    // Spectrogram with a 32-sample Hann window, one frame every 2 samples, zero-padded to 256 bins over [0, 0.5].
    const { frames, centres } = spectrogram(x, WINDOW, 2, 256)
    const peak = Math.max(...frames.map((f) => Math.max(...f)))
    const sFreqs = Array.from({ length: frames[0].length }, (_, k) => k / 256)
    const zS = sFreqs.map((_, k) => frames.map((f) => db(f[k] / peak, -FLOOR)))
    return { zW, freqs, times, zS, sFreqs, sTimes: centres, minW }
  }, [values.signal])

  const spectrogramLayer = useMemo(
    () =>
      heatmap(r.zS, {
        x: r.sTimes,
        y: r.sFreqs,
        range: [-FLOOR, 0],
        smooth: 'cells',
        ramp: palette.sequential,
        label: 'dB',
      }),
    [r],
  )
  const wvdLayer = useMemo(
    () =>
      heatmap(r.zW, {
        x: r.times,
        y: r.freqs,
        range: [-1, 1],
        centre: 0,
        smooth: 'cells',
        ramp: [...palette.diverging.negative, palette.diverging.midpoint[mode], ...palette.diverging.positive],
        label: 'W / max|W|',
      }),
    [r, mode],
  )
  const buildSpectrogram = useCallback(
    (fig: Figure) => cartesian([spectrogramLayer], { figure: fig, ...AXES }),
    [spectrogramLayer],
  )
  const buildWvd = useCallback((fig: Figure) => cartesian([wvdLayer], { figure: fig, ...AXES }), [wvdLayer])

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Sharper than a spectrogram, with cross-terms"
      caption="Left: the spectrogram with a 32-sample Hann window, in dB. Right: the Wigner–Ville distribution of the analytic signal, on a diverging scale because it takes negative values. For a single linear chirp the Wigner–Ville distribution lies on the chirp's instantaneous frequency, while the spectrogram spreads it over the window's bandwidth. With two tones it adds a third, oscillating ridge midway between them that belongs to neither: an interference term, positive and negative in alternation."
      controls={<Choice label="signal" value={values.signal} onChange={(v) => set({ signal: v })} options={SIGNALS} />}
      readouts={[{ label: 'most negative Wigner–Ville value (relative)', value: formatNumber(r.minW) }]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <div className="min-w-0 space-y-1">
          <div className="text-center text-xs text-muted-foreground">spectrogram (dB)</div>
          <ResponsiveChart aspect={1.1} build={buildSpectrogram} />
        </div>
        <div className="min-w-0 space-y-1">
          <div className="text-center text-xs text-muted-foreground">Wigner–Ville distribution</div>
          <ResponsiveChart aspect={1.1} build={buildWvd} />
        </div>
      </div>
    </FigureFrame>
  )
}
