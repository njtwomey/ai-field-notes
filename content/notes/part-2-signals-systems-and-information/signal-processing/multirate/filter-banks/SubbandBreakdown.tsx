import { useCallback, useMemo, useState } from 'react'
import palette from '@design/palette.json'
import { cartesian, heatmap, lines } from 'omai-render/charts'
import { extentOf, type Figure, niceRange, padRange, type Range, unionRange } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { convolve } from 'omai-engine/numerics/convolution'
import { Generator } from 'omai-engine/random'
import { firwin } from 'omai-engine/signal'
import { toFlat } from 'omai-engine/tensor'

const FS = 8000
const N = 4000
const TIME = Array.from({ length: N }, (_, n) => n / FS)

/**
 * Half a second of distinct events: a 500 Hz tone, an upward chirp, a click, then two tones at once (at band centres, 1.5 and 3 kHz). Each should light
 * up different subbands at different times.
 */
function testSignal(): number[] {
  const noise = new Generator(11).normal([N], 0, 0.02).data
  return TIME.map((t, n) => {
    let v = 0
    if (t < 0.15) v += Math.sin(2 * Math.PI * 500 * t)
    if (t >= 0.15 && t < 0.35) {
      // Linear chirp from 1000 to 3500 Hz over 0.2 s: phase 2π(f0 τ + (f1 − f0) τ² / (2T)).
      const tau = t - 0.15
      v += Math.sin(2 * Math.PI * (1000 * tau + (2500 * tau * tau) / (2 * 0.2)))
    }
    if (n >= 3040 && n < 3048) v += 4 * (n % 2 === 0 ? 1 : -1)
    if (t >= 0.4) v += 0.7 * Math.sin(2 * Math.PI * 1500 * t) + 0.7 * Math.sin(2 * Math.PI * 3000 * t)
    return v + noise[n]
  })
}

/**
 * Prototype lowpass: a Kaiser-windowed sinc with cutoff π/K, length 8K + 1, centred at D = 4K. Its taps at D ± rK are
 * zero for r ≠ 0 (sinc zeros) and 1/K at D, the Nyquist(K) property behind exact recombination.
 */
function prototype(k: number) {
  // firwin's unscaled taps are (1/K) sinc((j − D)/K) times the (symmetric) Kaiser window.
  const h = toFlat(firwin(8 * k + 1, 1 / k, { window: ['kaiser', 8], scale: false }))
  return { h, centre: 4 * k }
}

type Mode = 'magnitude' | 'real'
const MODES: { value: Mode; label: string }[] = [
  { value: 'magnitude', label: 'magnitude' },
  { value: 'real', label: 'real part' },
]
const T_RANGE: Range = [0, N / FS]

/** An axis range that grows with the data and never shrinks (restarting when `key` changes). */
function useHeld(values: readonly number[], key = ''): Range {
  const fit = niceRange(padRange(extentOf(values) ?? [0, 1], 0.04))
  const [held, setHeld] = useState({ key, range: fit })
  const next = held.key === key ? (unionRange([held.range, fit]) ?? fit) : fit
  if (held.key !== key || next[0] !== held.range[0] || next[1] !== held.range[1]) setHeld({ key, range: next })
  return next
}

export function SubbandBreakdown() {
  const tk = useTokens()
  const { values, set } = useParams({ channels: 16, band: 2, hop: 8, mode: 'magnitude' as Mode })
  const { mode } = values

  const r = useMemo(() => {
    const K = values.channels
    const x = testSignal()
    const { h, centre } = prototype(K)
    // Undecimated analysis: y_k[n] = Σ_j h[j] x[n − j] e^{i2πkj/K}, the input convolved with the prototype modulated
    // to band k (the first N samples of the full convolution, for the real and imaginary parts). Only bands 0..K/2 are
    // shown; the rest mirror them for a real input.
    const half = K / 2
    const band = (k: number, part: (a: number) => number) =>
      toFlat(
        convolve(
          x,
          h.map((v, j) => v * part((2 * Math.PI * k * j) / K)),
        ),
      ).slice(0, N)
    const re = Array.from({ length: half + 1 }, (_, k) => band(k, Math.cos))
    const im = Array.from({ length: half + 1 }, (_, k) => band(k, Math.sin))
    // Recombination: Σ over all K bands. Bands k and K − k are complex conjugates for real x, so the sum is
    // y_0 + 2 Σ_{0<k<K/2} Re y_k + y_{K/2}. By the Nyquist(K) property it equals x[n − D] exactly.
    const sum = Array.from({ length: N }, (_, n) => {
      let s = re[0][n] + re[half][n]
      for (let k = 1; k < half; k++) s += 2 * re[k][n]
      return s
    })
    let err = 0
    let ref = 0
    for (let n = centre; n < N; n++) {
      err = Math.max(err, Math.abs(sum[n] - x[n - centre]))
      ref = Math.max(ref, Math.abs(x[n - centre]))
    }
    return { x, re, im, sum, centre, K, half, relError: err / ref }
  }, [values.channels])

  const k = Math.min(values.band, r.half)
  const bandHz = (b: number) => (b * FS) / r.K
  // Band × time magnitudes in dB, decimated by `hop` for display.
  const map = useMemo(() => {
    const frames = Array.from({ length: Math.floor(N / values.hop) }, (_, m) => m * values.hop)
    const bands = Array.from({ length: r.half + 1 }, (_, b) => b)
    const z = bands.map((b) => frames.map((n) => 20 * Math.log10(Math.max(Math.hypot(r.re[b][n], r.im[b][n]), 1e-4))))
    return heatmap(z, {
      x: frames.map((n) => n / FS),
      y: bands.map((b) => (b * FS) / r.K),
      smooth: 'cells',
      ramp: palette.sequential,
      range: [-40, 0],
      label: 'magnitude (dB)',
    })
  }, [r, values.hop])
  const traceY = useMemo(
    () => TIME.map((_, n) => (mode === 'magnitude' ? Math.hypot(r.re[k][n], r.im[k][n]) : r.re[k][n])),
    [r, k, mode],
  )
  const shift = r.centre
  const inputRange = useHeld(r.x)
  const traceRange = useHeld(traceY, mode)
  const sumRange = useHeld([...r.x, ...r.sum])

  const input = useCallback(
    (fig: Figure) =>
      cartesian([lines([{ name: 'input', x: TIME, y: r.x, colour: tk.tab0 }])], {
        figure: fig,
        x: { label: 'time (s)', limits: T_RANGE },
        y: { label: '$x$', limits: inputRange },
      }),
    [r, inputRange, tk],
  )
  const bandsChart = useCallback(
    (fig: Figure) => cartesian([map], { figure: fig, x: { label: 'time (s)' }, y: { label: 'band centre (Hz)' } }),
    [map],
  )
  const trace = useCallback(
    (fig: Figure) =>
      cartesian(
        [lines([{ name: mode === 'magnitude' ? `|band ${k}|` : `Re band ${k}`, x: TIME, y: traceY, colour: tk.tab0 }])],
        { figure: fig, x: { label: 'time (s)', limits: T_RANGE }, y: { label: `band ${k}`, limits: traceRange } },
      ),
    [mode, k, traceY, traceRange, tk],
  )
  const recombination = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'input (delayed)', x: TIME.slice(shift), y: r.x.slice(0, N - shift), colour: tk.tab0 },
            { name: 'sum of all bands', x: TIME, y: r.sum, colour: tk.tab1, dash: 'dashed' },
          ]),
        ],
        { figure: fig, x: { label: 'time (s)', limits: T_RANGE }, y: { label: '$x$', limits: sumRange } },
      ),
    [r, shift, sumRange, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A signal broken into bands, and put back together"
      caption="The input holds four events in turn: a 500 Hz tone, a chirp rising from 1 to 3.5 kHz, a click, and two tones at 1.5 kHz and 3 kHz together. A $K$-channel DFT filter bank splits it into bands of width $f_s/K$. The map shows each band's magnitude over time: the tone lights one band, the chirp climbs through the bands, the click fills every band for an instant, and the final pair lights two bands at once. The trace below follows one band; drag the line on the map to choose it. Summing all the bands reproduces the input, delayed by the prototype's centre, to rounding error."
      controls={
        <>
          <NumberField
            label="channels $K$"
            value={values.channels}
            onChange={(v) => set({ channels: v })}
            min={4}
            max={32}
            step={4}
            integer
            ladder={[4, 8, 16, 32]}
          />
          <NumberField
            label="band shown (0 to $K/2$)"
            value={values.band}
            onChange={(v) => set({ band: v })}
            min={0}
            max={16}
            step={1}
            integer
            format={(v) => String(v)}
          />
          <NumberField
            label="display hop (samples)"
            value={values.hop}
            onChange={(v) => set({ hop: v })}
            min={1}
            max={32}
            step={1}
            integer
          />
          <Choice label="band trace" value={values.mode} options={MODES} onChange={(v) => set({ mode: v })} />
        </>
      }
      readouts={[
        { label: 'band width', value: `${formatNumber(FS / r.K)} Hz` },
        { label: `band ${k} centre`, value: `${formatNumber(bandHz(k))} Hz` },
        { label: 'prototype length', value: `${8 * r.K + 1} taps` },
        { label: 'delay', value: `${r.centre} samples` },
        { label: 'recombination error (relative)', value: r.relError.toExponential(1) },
      ]}
    >
      <div className="flex flex-col gap-4">
        <ResponsiveChart aspect={720 / 160} narrowAspect={2.6} build={input} />
        <ResponsiveChart
          aspect={720 / 260}
          narrowAspect={1.5}
          build={bandsChart}
          overlay={
            <DraggableLine
              colour={tk.tab2}
              axis="y"
              value={bandHz(k)}
              onChange={(hz) => set({ band: Math.max(0, Math.min(r.half, Math.round(hz / (FS / r.K)))) })}
              min={0}
              max={FS / 2}
              label={`band ${k}`}
            />
          }
        />
        <ResponsiveChart aspect={720 / 160} narrowAspect={2.6} build={trace} />
        <ResponsiveChart aspect={720 / 160} narrowAspect={2.6} build={recombination} />
      </div>
    </FigureFrame>
  )
}
