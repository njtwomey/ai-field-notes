import { useCallback, useMemo } from 'react'
import palette from '@design/palette.json'
import { cartesian, heatmap } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams } from 'omai-render/react'
import { applyBank, chirp, harmonicTone, melFilterBank, powerSpectrogram } from '../_shared/audio'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item } from 'omai-engine/tensor'

const FS = 16000
const LENGTH = 2 * FS
const SIZE = 400 // 25 ms
const HOP = 160 // 10 ms
const MELS = 80

/** Two seconds of speech-like test audio: a tone with a gliding pitch, a pause, a chirp, and a steady chord. */
function logMel(): number[][] {
  const tone = harmonicTone(180, FS, LENGTH, 15)
  const sweep = chirp(300, 3000, FS, LENGTH)
  const upper = harmonicTone(330, FS, LENGTH, 8)
  const chord = harmonicTone(262, FS, LENGTH, 8).map((v, n) => v + upper[n])
  const x = Array.from({ length: LENGTH }, (_, n) => {
    const t = n / FS
    if (t < 0.6) return tone[n]
    if (t < 0.75) return 0
    if (t < 1.3) return sweep[n]
    return chord[n]
  })
  const { power } = powerSpectrogram(x, SIZE, HOP, 512)
  const bank = melFilterBank(MELS, 512, FS, 20, FS / 2, 'slaney')
  const mel = applyBank(power, bank.filters).map((f) => f.map((v) => Math.log(v + 1e-8)))
  // Per-band normalisation to zero mean, as in the SpecAugment setup; masks then set values to 0 (the mean).
  const T = mel.length
  for (let m = 0; m < MELS; m++) {
    const mu = mel.reduce((s, f) => s + f[m], 0) / T
    mel.forEach((f) => (f[m] -= mu))
  }
  return mel // frames × bands
}

const RANGE: [number, number] = [-6, 6]

/** SpecAugment on a log-mel spectrogram: time warping, frequency masks and time masks, with their sampling rules. */
export function SpecAugmentDemo() {
  const { values, set } = useParams({ W: 40, F: 27, mF: 2, T: 40, mT: 2, seed: 1 })
  const base = useMemo(() => logMel(), [])

  const r = useMemo(() => {
    const g = new Generator(keyFromPath(0, values.seed))
    const tau = base.length
    const nu = MELS
    // Time warp: a centre point c in (W, τ − W) moves to c + w, w ~ U(−W, W); both sides stretch linearly.
    let warped = base
    if (values.W > 0 && tau > 2 * values.W) {
      const c = values.W + item(g.uniform([])) * (tau - 2 * values.W)
      const w = (2 * item(g.uniform([])) - 1) * values.W
      warped = Array.from({ length: tau }, (_, t) => {
        const src = t < c + w ? (t * c) / (c + w) : c + ((t - (c + w)) * (tau - c)) / (tau - c - w)
        const i = Math.min(tau - 2, Math.max(0, Math.floor(src)))
        const frac = Math.min(1, Math.max(0, src - i))
        return base[i].map((v, m) => (1 - frac) * v + frac * base[i + 1][m])
      })
    }
    const out = warped.map((f) => [...f])
    const freqMasks: [number, number][] = []
    for (let j = 0; j < values.mF; j++) {
      const f = Math.floor(item(g.uniform([])) * (values.F + 1))
      const f0 = Math.floor(item(g.uniform([])) * (nu - f))
      freqMasks.push([f0, f])
      out.forEach((frame) => frame.fill(0, f0, f0 + f))
    }
    const timeMasks: [number, number][] = []
    for (let j = 0; j < values.mT; j++) {
      const t = Math.floor(item(g.uniform([])) * (values.T + 1))
      const t0 = Math.floor(item(g.uniform([])) * (tau - t))
      timeMasks.push([t0, t])
      for (let i = t0; i < t0 + t; i++) out[i].fill(0)
    }
    const toRows = (grid: number[][]) => grid[0].map((_, m) => grid.map((f) => f[m]))
    return { original: toRows(base), augmented: toRows(out), freqMasks, timeMasks }
  }, [base, values.W, values.F, values.mF, values.T, values.mT, values.seed])

  const times = useMemo(() => base.map((_, t) => (t * HOP) / FS), [base])
  const bands = useMemo(() => Array.from({ length: MELS }, (_, m) => m), [])
  const originalLayer = useMemo(
    () =>
      heatmap(r.original, {
        x: times,
        y: bands,
        smooth: 'cells',
        ramp: palette.sequential,
        range: RANGE,
        label: 'normalised log energy',
      }),
    [r.original, times, bands],
  )
  const augmentedLayer = useMemo(
    () =>
      heatmap(r.augmented, {
        x: times,
        y: bands,
        smooth: 'cells',
        ramp: palette.sequential,
        range: RANGE,
        label: 'normalised log energy',
      }),
    [r.augmented, times, bands],
  )
  const top = useCallback(
    (fig: Figure) => cartesian([originalLayer], { figure: fig, x: { label: 'time (s)' }, y: { label: 'mel band' } }),
    [originalLayer],
  )
  const bottom = useCallback(
    (fig: Figure) => cartesian([augmentedLayer], { figure: fig, x: { label: 'time (s)' }, y: { label: 'mel band' } }),
    [augmentedLayer],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="SpecAugment"
      caption="A normalised 80-band log-mel spectrogram (25 ms windows, 10 ms hop) before (top) and after (bottom) augmentation. Time warping moves a random centre point by up to $W$ frames and stretches both sides; each frequency mask zeroes $f \sim U[0, F]$ consecutive bands, and each time mask $t \sim U[0, T]$ consecutive frames, at uniformly random positions. Zero is the mean after normalisation, so masked regions carry no information. Step the seed to draw new augmentations."
      controls={
        <>
          <NumberField
            label="time warp $W$ (frames)"
            value={values.W}
            onChange={(v) => set({ W: v })}
            min={0}
            max={80}
            step={1}
            integer
          />
          <NumberField
            label="frequency mask $F$ (bands)"
            value={values.F}
            onChange={(v) => set({ F: v })}
            min={0}
            max={40}
            step={1}
            integer
          />
          <NumberField
            label="frequency masks $m_F$"
            value={values.mF}
            onChange={(v) => set({ mF: v })}
            min={0}
            max={4}
            step={1}
            integer
          />
          <NumberField
            label="time mask $T$ (frames)"
            value={values.T}
            onChange={(v) => set({ T: v })}
            min={0}
            max={100}
            step={1}
            integer
          />
          <NumberField
            label="time masks $m_T$"
            value={values.mT}
            onChange={(v) => set({ mT: v })}
            min={0}
            max={4}
            step={1}
            integer
          />
          <NumberField
            label="seed"
            value={values.seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={40}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        {
          label: 'frequency masks [start, width]',
          value: r.freqMasks.map(([a, b]) => `[${a}, ${b}]`).join(' ') || '—',
        },
        { label: 'time masks [start, width]', value: r.timeMasks.map(([a, b]) => `[${a}, ${b}]`).join(' ') || '—' },
      ]}
    >
      <div className="flex flex-col gap-4">
        <ResponsiveChart aspect={720 / 220} narrowAspect={1.8} build={top} />
        <ResponsiveChart aspect={720 / 220} narrowAspect={1.8} build={bottom} />
      </div>
    </FigureFrame>
  )
}
