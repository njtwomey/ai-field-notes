import { useCallback, useMemo } from 'react'
import palette from '@design/palette.json'
import { cartesian, heatmap } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, Select } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { stft } from '../_shared/audio'
import { Generator } from 'omai-engine/random'
import { item } from 'omai-engine/tensor'

const FS = 8000
const LENGTH = 2 * FS
const SIZE = 256
const HOP = 128
const LEAD = 0.3 // seconds of noise before the tone, used to estimate the noise spectrum

type Method = 'subtraction' | 'wiener'
const METHODS: { value: Method; label: string }[] = [
  { value: 'subtraction', label: 'power subtraction' },
  { value: 'wiener', label: 'Wiener, decision-directed' },
]

/**
 * Magnitude-domain speech enhancement on a gliding harmonic tone in white noise. The noise power spectrum is averaged
 * over the leading noise-only frames. Spectral subtraction removes α times that power with a spectral floor β; the
 * Wiener rule applies SNR/(1+SNR) with the decision-directed a priori SNR.
 */
export function SpectralSubtraction() {
  const { values, set } = useParams({ method: 'subtraction' as Method, snrDb: 0, alpha: 2, floor: 0.02 })

  const r = useMemo(() => {
    const g = new Generator(8)
    // A tone gliding from 200 to 300 Hz with 8 harmonics, silent for the first LEAD seconds.
    const clean = Array.from({ length: LENGTH }, (_, n) => {
      const t = n / FS
      if (t < LEAD) return 0
      const u = t - LEAD
      const phase = 2 * Math.PI * (200 * u + (100 * u * u) / (2 * (LENGTH / FS - LEAD)))
      let s = 0
      for (let h = 1; h <= 8; h++) s += Math.cos(h * phase) / h
      return s
    })
    const cleanPower = clean.reduce((a, v) => a + v * v, 0) / (LENGTH * (1 - LEAD / (LENGTH / FS)))
    const sigma = Math.sqrt(cleanPower / 10 ** (values.snrDb / 10))
    const noisy = clean.map((v) => v + sigma * item(g.normal([])))
    const X = stft(noisy, SIZE, HOP).frames
    const S = stft(clean, SIZE, HOP).frames
    const leadFrames = Math.floor((LEAD * FS - SIZE) / HOP) + 1
    const bins = X[0].length
    const noisePower = Array.from(
      { length: bins },
      (_, k) => X.slice(0, leadFrames).reduce((a, f) => a + f[k] * f[k], 0) / leadFrames,
    )
    const enhanced: number[][] = []
    for (const frame of X) {
      const prevClean = enhanced.at(-1) ?? new Array<number>(bins).fill(0)
      const out = Array.from(frame, (m, k) => {
        const p = m * m
        if (values.method === 'subtraction')
          return Math.sqrt(Math.max(p - values.alpha * noisePower[k], values.floor * p))
        // Decision-directed a priori SNR (Ephraim–Malah), then the Wiener gain.
        const post = p / noisePower[k]
        const prio = 0.98 * ((prevClean[k] * prevClean[k]) / noisePower[k]) + 0.02 * Math.max(post - 1, 0)
        return m * (prio / (1 + prio))
      })
      enhanced.push(out)
    }
    const snr = (est: number[][]) => {
      let sig = 0
      let err = 0
      S.forEach((f, t) => f.forEach((v, k) => ((sig += v * v), (err += (est[t][k] - v) ** 2))))
      return 10 * Math.log10(sig / err)
    }
    const toDb = (grid: number[][]) => {
      const top = Math.max(...grid.flat())
      return grid[0].map((_, k) => grid.map((f) => Math.max(-60, 20 * Math.log10(f[k] / top + 1e-12))))
    }
    const Xarr = X.map((f) => Array.from(f))
    return {
      times: X.map((_, t) => (t * HOP + SIZE / 2) / FS),
      freqs: Array.from({ length: bins }, (_, k) => (k * FS) / SIZE),
      noisyDb: toDb(Xarr),
      enhancedDb: toDb(enhanced),
      before: snr(Xarr),
      after: snr(enhanced),
    }
  }, [values.method, values.snrDb, values.alpha, values.floor])

  const noisyLayer = useMemo(
    () =>
      heatmap(r.noisyDb, {
        x: r.times,
        y: r.freqs,
        smooth: 'cells',
        ramp: palette.sequential,
        range: [-60, 0],
        label: 'dB',
      }),
    [r],
  )
  const enhancedLayer = useMemo(
    () =>
      heatmap(r.enhancedDb, {
        x: r.times,
        y: r.freqs,
        smooth: 'cells',
        ramp: palette.sequential,
        range: [-60, 0],
        label: 'dB',
      }),
    [r],
  )
  const top = useCallback(
    (fig: Figure) => cartesian([noisyLayer], { figure: fig, x: { label: 'time (s)' }, y: { label: 'frequency (Hz)' } }),
    [noisyLayer],
  )
  const bottom = useCallback(
    (fig: Figure) =>
      cartesian([enhancedLayer], { figure: fig, x: { label: 'time (s)' }, y: { label: 'frequency (Hz)' } }),
    [enhancedLayer],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Spectral subtraction and the Wiener rule"
      caption="A gliding harmonic tone in white noise; the first 0.3 s is noise only and gives the noise estimate. Top: the noisy spectrogram. Bottom: after enhancement. Plain subtraction ($\alpha = 1$, no floor) leaves isolated random peaks wherever the noise happened to exceed its average: musical noise. Over-subtraction and a spectral floor suppress them at the cost of thinning the signal. The Wiener rule with a decision-directed a priori SNR smooths the gain over time and gives much less musical noise. The readouts compare magnitudes with the clean signal's."
      controls={
        <>
          <Select
            width="auto"
            label="method"
            value={values.method}
            options={METHODS}
            onChange={(v) => set({ method: v })}
          />
          <NumberField
            label="input SNR (dB)"
            value={values.snrDb}
            onChange={(v) => set({ snrDb: v })}
            min={-10}
            max={15}
            step={1}
            integer
          />
          <NumberField
            label="over-subtraction α"
            value={values.alpha}
            onChange={(v) => set({ alpha: v })}
            min={1}
            max={5}
            step={0.1}
          />
          <NumberField
            label="spectral floor β"
            value={values.floor}
            onChange={(v) => set({ floor: v })}
            min={0}
            max={0.3}
            step={0.01}
          />
        </>
      }
      readouts={[
        { label: 'magnitude SNR, noisy', value: `${formatNumber(r.before)} dB` },
        { label: 'magnitude SNR, enhanced', value: `${formatNumber(r.after)} dB` },
      ]}
    >
      <div className="flex flex-col gap-4">
        <ResponsiveChart aspect={720 / 220} narrowAspect={1.8} build={top} />
        <ResponsiveChart aspect={720 / 220} narrowAspect={1.8} build={bottom} />
      </div>
    </FigureFrame>
  )
}
