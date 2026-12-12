import { useCallback, useMemo } from 'react'
import { cartesian, histogram } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, Select, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { getWindow } from 'omai-engine/signal'
import { toFlat } from 'omai-engine/tensor'
import { magnitudeSpectrum } from '../_shared/audio'

const FS = 16000
const N = 4096
const NAMES = ['C', 'C♯', 'D', 'D♯', 'E', 'F', 'F♯', 'G', 'G♯', 'A', 'A♯', 'B']

/** MIDI numbers of the notes in each chord (C4 = 60). */
const CHORDS = {
  cmaj: [60, 64, 67],
  amin: [57, 60, 64],
  g7: [55, 59, 62, 65],
  single: [60],
} as const
type Chord = keyof typeof CHORDS
const CHORD_OPTIONS: { value: Chord; label: string }[] = [
  { value: 'single', label: 'single C' },
  { value: 'cmaj', label: 'C major' },
  { value: 'amin', label: 'A minor' },
  { value: 'g7', label: 'G7' },
]

const midiToHz = (m: number) => 440 * 2 ** ((m - 69) / 12)

/** Bars of width 0.8 centred on whole numbers: one bin around each, with empty gaps between them. */
const barBins = (ks: readonly number[]): number[] => ks.flatMap((k) => [k - 0.4, k + 0.4])

/**
 * A chroma vector: each FFT bin's power is added to the pitch class of its nearest equal-tempered pitch, over a
 * frequency range, and the 12 values are normalised to a maximum of 1.
 */
export function ChromaChord() {
  const tk = useTokens()
  const { values, set } = useParams({ chord: 'cmaj' as Chord, harmonics: 6, decay: 0.6 })

  const r = useMemo(() => {
    const w = toFlat(getWindow('hann', N))
    const x = Array.from(
      { length: N },
      (_, n) =>
        CHORDS[values.chord].reduce((s, m) => {
          let v = 0
          for (let h = 1; h <= values.harmonics; h++)
            v += values.decay ** (h - 1) * Math.cos((2 * Math.PI * h * midiToHz(m) * n) / FS)
          return s + v
        }, 0) * w[n],
    )
    const mag = magnitudeSpectrum(x, N)
    const chroma = new Array(12).fill(0)
    for (let k = 1; k < mag.length; k++) {
      const f = (k * FS) / N
      if (f < 60 || f > 5000) continue
      const midi = 69 + 12 * Math.log2(f / 440)
      chroma[((Math.round(midi) % 12) + 12) % 12] += mag[k] * mag[k]
    }
    const top = Math.max(...chroma)
    return chroma.map((v) => v / top)
  }, [values.chord, values.harmonics, values.decay])

  const inChord = new Set(CHORDS[values.chord].map((m) => m % 12))
  const strongest = r.indexOf(Math.max(...r))

  const build = useCallback(
    (fig: Figure) => {
      const tones = [...new Set(CHORDS[values.chord].map((m) => m % 12))].sort((a, b) => a - b)
      const others = NAMES.map((_, c) => c).filter((c) => !tones.includes(c))
      return cartesian(
        [
          histogram(tones, {
            bins: barBins(tones),
            weights: tones.map((c) => r[c]),
            name: 'chord tones',
            colour: tk.tab0,
            opacity: 1,
          }),
          histogram(others, {
            bins: barBins(others),
            weights: others.map((c) => r[c]),
            name: 'other pitch classes',
            colour: tk.muted,
            opacity: 1,
          }),
        ],
        {
          figure: fig,
          x: { label: 'pitch class (C = 0 … B = 11)', limits: [-0.5, 11.5] },
          y: { label: 'normalised energy', limits: [0, 1.05] },
        },
      )
    },
    [r, values.chord, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The chroma vector of a chord"
      caption="Notes with decaying harmonics, analysed with one 4096-point FFT; each bin's power is folded onto the nearest of the 12 pitch classes, C = 0 to B = 11, regardless of octave. The chord tones dominate. Harmonics leak into other classes: the 3rd harmonic of each note is its fifth an octave up and the 5th harmonic its major third two octaves up, so a single C gains G and E. Brighter tones, with more and stronger harmonics, spread the chroma further."
      controls={
        <>
          <Select label="chord" value={values.chord} options={CHORD_OPTIONS} onChange={(v) => set({ chord: v })} />
          <NumberField
            label="harmonics per note"
            value={values.harmonics}
            onChange={(v) => set({ harmonics: v })}
            min={1}
            max={12}
            step={1}
            integer
          />
          <NumberField
            label="harmonic amplitude ratio"
            value={values.decay}
            onChange={(v) => set({ decay: v })}
            min={0.2}
            max={1}
            step={0.05}
          />
        </>
      }
      readouts={[
        {
          label: 'notes',
          value: CHORDS[values.chord].map((m) => `${NAMES[m % 12]}${Math.floor(m / 12) - 1}`).join(' '),
        },
        { label: 'strongest class', value: NAMES[strongest] },
        {
          label: 'largest non-chord class',
          value: formatNumber(Math.max(...NAMES.map((_, c) => (inChord.has(c) ? 0 : r[c])))),
        },
      ]}
    >
      <ResponsiveChart aspect={720 / 300} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
