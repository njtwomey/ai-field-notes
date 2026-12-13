import { useCallback, useMemo, useState } from 'react'
import palette from '@design/palette.json'
import { cartesian, heatmap, lines } from 'omai-render/charts'
import { extentOf, type Figure, niceRange, padRange, type Range, unionRange } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber, type Tokens } from 'omai-render/theme'
import { stft } from '../_shared/audio'
import { nmfAlgorithm } from 'omai-engine/decomposition'
import { Generator } from 'omai-engine/random'
import { runAlgorithm } from 'omai-engine/trace'
import { item } from 'omai-engine/tensor'

const FS = 8000
const SIZE = 512
const HOP = 256
const BINS = 97 // 0–1.5 kHz
const LENGTH = 3 * FS

/** Two instruments: a low note repeating every 0.5 s and a higher note held in two long phrases. */
function mixture() {
  const low = new Array(LENGTH).fill(0)
  const high = new Array(LENGTH).fill(0)
  const note = (out: number[], f0: number, start: number, dur: number, decay: number) => {
    const n0 = Math.round(start * FS)
    for (let i = 0; i < dur * FS && n0 + i < LENGTH; i++) {
      const env = Math.exp(-i / (decay * FS))
      let s = 0
      for (let h = 1; h <= 5; h++) s += Math.cos((2 * Math.PI * h * f0 * i) / FS) / h
      out[n0 + i] += env * s
    }
  }
  for (let t = 0.1; t < 2.9; t += 0.5) note(low, 196, t, 0.3, 0.08)
  note(high, 523, 0.4, 0.9, 1)
  note(high, 523, 1.7, 1.0, 1)
  return { low, high, mix: low.map((v, n) => v + 0.6 * high[n]) }
}

const magnitudes = (x: number[]) => stft(x, SIZE, HOP).frames.map((f) => Array.from(f.slice(0, BINS)))

/** Palette slot k of the site's categorical colours. */
const slotColour = (t: Tokens, k: number): string =>
  [t.tab0, t.tab1, t.tab2, t.tab3, t.tab4, t.tab5, t.tab6, t.tab7][k] ?? t.fg

/** An axis range that grows with the data and never shrinks (restarting when `key` changes). */
function useHeld(values: readonly number[], key = ''): Range {
  const fit = niceRange(padRange(extentOf(values) ?? [0, 1], 0.04))
  const [held, setHeld] = useState({ key, range: fit })
  const next = held.key === key ? (unionRange([held.range, fit]) ?? fit) : fit
  if (held.key !== key || next[0] !== held.range[0] || next[1] !== held.range[1]) setHeld({ key, range: next })
  return next
}

/**
 * NMF of the mixture's magnitude spectrogram V ≈ W H with the Kullback–Leibler multiplicative updates, then soft masks
 * W_k H_k / (W H) applied to V to separate each component.
 */
export function NmfSeparation() {
  const tk = useTokens()
  const { values, set } = useParams({ rank: 2, iterations: 120 })
  const data = useMemo(() => {
    return { V: magnitudes(mixture().mix) }
  }, [])

  const r = useMemo(() => {
    const V = data.V // frames × bins, i.e. V transposed; W is bins × K, H is K × frames
    const T = V.length
    const F = BINS
    const K = values.rank
    const g = new Generator(3)
    const W0 = Array.from({ length: F }, () => Array.from({ length: K }, () => 0.5 + item(g.uniform([]))))
    const H0 = Array.from({ length: K }, () => Array.from({ length: T }, () => 0.5 + item(g.uniform([]))))
    // The engine factorises V (frames × bins) ≈ Hᵀ Wᵀ; its first factor is Hᵀ, so it updates H then W, as the figure did.
    const run = runAlgorithm(
      nmfAlgorithm(
        V,
        Array.from({ length: T }, (_, t) => H0.map((row) => row[t] ?? 0)),
        Array.from({ length: K }, (_, k) => W0.map((row) => row[k] ?? 0)),
        { loss: 'kullback-leibler', tol: 0 },
      ),
      { maxSteps: values.iterations },
    )
    const W = Array.from({ length: F }, (_, f) => run.state.h.map((row) => row[f] ?? 0))
    const H = Array.from({ length: K }, (_, k) => run.state.w.map((row) => row[k] ?? 0))
    const WH = Array.from({ length: F }, (_, f) =>
      Array.from({ length: T }, (_, t) => W[f].reduce((s, w, k) => s + w * H[k][t], 1e-12)),
    )
    // The engine's error is sqrt(2 D_KL(V ‖ WH)).
    const kl = run.state.error ** 2 / 2
    // The component whose activation varies most in time is the repeated low note.
    const busy = H.map((h) => {
      const m = h.reduce((a, b) => a + b, 0) / T
      return h.reduce((s, v) => s + (v - m) ** 2, 0)
    })
    const lowK = busy.indexOf(Math.max(...busy))
    const masked = Array.from({ length: F }, (_, f) =>
      Array.from({ length: T }, (_, t) => (V[t][f] * W[f][lowK] * H[lowK][t]) / WH[f][t]),
    )
    const dB = (grid: number[][]) => {
      const top = Math.max(...grid.flat())
      return grid.map((row) => row.map((v) => Math.max(-60, 20 * Math.log10(v / top + 1e-12))))
    }
    const mixture = Array.from({ length: F }, (_, f) => Array.from({ length: T }, (_, t) => V[t][f]))
    return { H, kl, mixture: dB(mixture), masked: dB(masked), lowK }
  }, [data, values.rank, values.iterations])

  const times = useMemo(() => data.V.map((_, t) => (t * HOP + SIZE / 2) / FS), [data])
  const freqs = useMemo(() => Array.from({ length: BINS }, (_, k) => (k * FS) / SIZE), [])
  const mixtureLayer = useMemo(
    () =>
      heatmap(r.mixture, {
        x: times,
        y: freqs,
        smooth: 'cells',
        ramp: palette.sequential,
        range: [-60, 0],
        label: 'dB',
      }),
    [r.mixture, times, freqs],
  )
  const maskedLayer = useMemo(
    () =>
      heatmap(r.masked, {
        x: times,
        y: freqs,
        smooth: 'cells',
        ramp: palette.sequential,
        range: [-60, 0],
        label: 'dB',
      }),
    [r.masked, times, freqs],
  )
  const activationRange = useHeld(r.H.flat())
  const top = useCallback(
    (fig: Figure) =>
      cartesian([mixtureLayer], { figure: fig, x: { label: 'time (s)' }, y: { label: 'frequency (Hz)' } }),
    [mixtureLayer],
  )
  const middle = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(
            r.H.map((h, k) => ({
              name: `component ${k + 1}${k === r.lowK ? ' (masked below)' : ''}`,
              x: times,
              y: h,
              colour: slotColour(tk, k),
            })),
          ),
        ],
        {
          figure: fig,
          x: { label: 'time (s)', limits: [times[0], times[times.length - 1]] },
          y: { label: 'activation', limits: activationRange },
        },
      ),
    [r, times, activationRange, tk],
  )
  const bottom = useCallback(
    (fig: Figure) =>
      cartesian([maskedLayer], { figure: fig, x: { label: 'time (s)' }, y: { label: 'frequency (Hz)' } }),
    [maskedLayer],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Separating two notes with NMF"
      caption="A repeated low note (196 Hz, every half second) and a sustained higher note (523 Hz) mixed together. NMF factorises the mixture's magnitude spectrogram into spectral templates $W$ and activations $H$ with the KL multiplicative updates. With rank 2, each component learns one note's harmonic template and its activations say when it sounds (middle). Masking the mixture with one component's share $W_k H_k / W H$ recovers that note alone (bottom). Rank 1 cannot separate them; higher ranks split one note over several components."
      controls={
        <>
          <NumberField
            label="rank $K$"
            value={values.rank}
            onChange={(v) => set({ rank: v })}
            min={1}
            max={4}
            step={1}
            integer
          />
          <NumberField
            label="iterations"
            value={values.iterations}
            onChange={(v) => set({ iterations: v })}
            min={1}
            max={300}
            step={1}
            integer
          />
        </>
      }
      readouts={[{ label: 'generalised KL $D(V \\,\\|\\, WH)$', value: formatNumber(r.kl) }]}
    >
      <div className="flex flex-col gap-4">
        <ResponsiveChart aspect={720 / 220} narrowAspect={1.8} build={top} />
        <ResponsiveChart aspect={720 / 200} narrowAspect={2} build={middle} />
        <ResponsiveChart aspect={720 / 220} narrowAspect={1.8} build={bottom} />
      </div>
    </FigureFrame>
  )
}
