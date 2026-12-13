import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { chirp, harmonicTone, powerSpectrogram } from '../_shared/audio'
import { Generator } from 'omai-engine/random'
import { audio } from 'omai-engine/signal'
import { item, toFlat } from 'omai-engine/tensor'

const FS = 16000
const LENGTH = 16000
const SIZE = 512
const HOP = 256

/** A harmonic tone, white noise, then a rising chirp: three sounds with very different spectral shapes. */
function testSignal(noiseLevel: number) {
  const g = new Generator(9)
  const tone = harmonicTone(220, FS, LENGTH, 10)
  const sweep = chirp(200, 6000, FS, LENGTH)
  return Array.from({ length: LENGTH }, (_, n) => {
    const t = n / FS
    const base = t < 0.33 ? 0.5 * tone[n] : t < 0.66 ? 0.5 * item(g.normal([])) : 0.7 * sweep[n]
    return base + noiseLevel * item(g.normal([]))
  })
}

/**
 * Frame-level spectral features over time: centroid and 85% roll-off in Hz, and flatness and zero-crossing rate on
 * a 0–1 scale.
 */
export function FeatureTracks() {
  const tk = useTokens()
  const { values, set } = useParams({ noise: 0 })

  const r = useMemo(() => {
    const x = testSignal(values.noise)
    const { power, centres } = powerSpectrogram(x, SIZE, HOP)
    // The engine's spectral features take bins × frames; each is weighted by the power spectrum.
    const S = power[0].map((_, k) => power.map((frame) => frame[k]))
    const centroids = toFlat(audio.spectralCentroid(S, FS))
    const rolloffs = toFlat(audio.spectralRolloff(S, FS, 0.85))
    const flatnesses = toFlat(audio.spectralFlatness(S, { power: 1, amin: 1e-20 }))
    const features = power.map((_, t) => {
      const centroid = centroids[t] ?? NaN
      const rolloff = rolloffs[t] ?? NaN
      const flatness = flatnesses[t] ?? NaN
      const start = t * HOP
      let crossings = 0
      for (let n = start + 1; n < start + SIZE; n++) if (Math.sign(x[n]) !== Math.sign(x[n - 1])) crossings++
      return { centroid, rolloff, flatness, zcr: crossings / (SIZE - 1) }
    })
    return { times: centres.map((c) => c / FS), features }
  }, [values.noise])

  const mid = r.features[Math.floor(r.features.length / 2)]
  const tRange = useMemo((): [number, number] => [r.times[0], r.times[r.times.length - 1]], [r])

  const hz = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'spectral centroid', x: r.times, y: r.features.map((f) => f.centroid), colour: tk.tab0 },
            { name: '85% roll-off', x: r.times, y: r.features.map((f) => f.rolloff), colour: tk.tab1 },
          ]),
        ],
        { figure: fig, x: { label: 'time (s)', limits: tRange }, y: { label: 'Hz', limits: [0, FS / 2] } },
      ),
    [r, tRange, tk],
  )
  const unit = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'spectral flatness', x: r.times, y: r.features.map((f) => f.flatness), colour: tk.tab2 },
            {
              name: 'zero-crossing rate (per sample)',
              x: r.times,
              y: r.features.map((f) => f.zcr),
              colour: tk.tab3,
            },
          ]),
        ],
        { figure: fig, x: { label: 'time (s)', limits: tRange }, y: { label: 'value', limits: [0, 1] } },
      ),
    [r, tRange, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Spectral features over time"
      caption="Three sounds in turn: a 220 Hz harmonic tone, white noise, and a chirp rising from 200 Hz to 6 kHz, with optional added noise. Left: the centroid and 85% roll-off track where the energy sits, low for the tone, near the middle of the band for noise, and rising with the chirp. Right: flatness is near 0 for tonal sounds and about 0.56 for white noise, $e^{-\gamma}$, because white-noise periodogram bins are exponentially distributed; the zero-crossing rate follows the dominant frequency, about $2f/f_s$ per sample for a pure tone. Adding noise pulls every feature towards the noise values."
      controls={
        <NumberField
          label="added noise level"
          value={values.noise}
          onChange={(v) => set({ noise: v })}
          min={0}
          max={0.3}
          step={0.01}
        />
      }
      readouts={[
        { label: 'noise section centroid', value: `${formatNumber(mid.centroid)} Hz` },
        { label: 'noise section flatness', value: formatNumber(mid.flatness) },
      ]}
    >
      <div className="grid gap-4 lg:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={720 / 280} narrowAspect={1.25} build={hz} />
        <ResponsiveChart className="min-w-0" aspect={720 / 280} narrowAspect={1.25} build={unit} />
      </div>
    </FigureFrame>
  )
}
