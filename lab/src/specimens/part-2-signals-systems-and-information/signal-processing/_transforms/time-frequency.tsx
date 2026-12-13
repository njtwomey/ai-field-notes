/**
 * "Time–frequency: STFT, wavelets, Wigner–Ville": one test signal (a chirp, two tones and a click) under the STFT with
 * its window-length trade-off, the Morlet CWT, the Wigner–Ville distribution and its smoothed forms, the reassigned
 * spectrogram and the synchrosqueezed STFT; and the Wigner–Ville cross-term between two draggable atoms. Every
 * transform is omai-engine's; the reassigned spectrogram is binned onto a grid by the page's `reassignedGrid`.
 */
import {
  cwt,
  hann,
  magnitudeDb,
  pseudoWignerVille,
  smoothedPseudoWignerVille,
  spectrogram,
  synchrosqueeze,
  wignerVille,
} from 'omai-engine/signal'
import { absComplex, toFlat, type Value } from 'omai-engine/tensor'
import { cartesian, heatmap, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  chain,
  ControlPanel,
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  onGrid,
  ResponsiveChart,
  useParams,
  useTokens,
  Select,
} from 'omai-render/react'
import { useCallback, useMemo } from 'react'
import { reassignedGrid } from '../_shared/compute'
import { fmt, range } from './common'

const FS = 512
const N = 512
const TAU = 2 * Math.PI

/** The test signal: a linear chirp 30 → 220 Hz, a 60 Hz tone (first half), a 160 Hz tone (from 0.35 s), a click at 0.75 s. */
function testSignal(): number[] {
  return range(N).map((i) => {
    const t = i / FS
    const chirp = Math.cos(TAU * (30 * t + 95 * t * t))
    const low = t < 0.5 ? 0.7 * Math.cos(TAU * 60 * t) : 0
    const high = t > 0.35 ? 0.6 * Math.cos(TAU * 160 * t + 0.3) : 0
    const click = i === Math.round(0.75 * FS) ? 4 : 0
    return chirp + low + high + click
  })
}

/** The rows of a `[rows, cols]` value, every `step`-th column. */
function rowsOf(v: Value, step = 1): number[][] {
  const [r = 0, c = 0] = v.shape
  const flat = toFlat(v)
  return Array.from({ length: r }, (_, i) => {
    const row = flat.slice(i * c, (i + 1) * c)
    return step === 1 ? row : row.filter((_, j) => j % step === 0)
  })
}

/** A raster in dB relative to its peak, clipped `rangeDb` below it (omai-engine `magnitudeDb`), for display. */
function decibelRows(values: Parameters<typeof magnitudeDb>[0], rangeDb = 50, power = true): number[][] {
  return rowsOf(magnitudeDb(values, { power, ref: 'max', topDb: rangeDb }))
}

/** A signed distribution scaled so a third of its peak maps to ±1, and clipped, so weaker terms show. */
function signedRows(values: Value, step: number, fraction = 3): number[][] {
  const r = rowsOf(values, step)
  const peak = Math.max(...r.map((row) => Math.max(...row.map(Math.abs)))) / fraction || 1
  return r.map((row) => row.map((u) => Math.max(-1, Math.min(1, u / peak))))
}

const TRUTH = {
  chirp: { t: [0, 1], f: [30, 220] },
}

// ── 1. The STFT's window-length trade-off ─────────────────────────────────────────────────────────────────────────

export function StftTradeOffFigure() {
  const t = useTokens()
  const { values, set } = useParams({ nperseg: 64 })
  const L = values.nperseg
  const x = useMemo(() => testSignal(), [])
  const view = useMemo(() => {
    const sg = spectrogram(x, { fs: FS, nperseg: L, noverlap: L - Math.max(1, L / 16), window: 'hann' })
    return { t: toFlat(sg.times), f: toFlat(sg.frequencies), z: decibelRows(sg.values) }
  }, [x, L])
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          heatmap(view.z, { x: view.t, y: view.f, smooth: 'cells', ramp: 'blues', label: 'power (dB)' }),
          lines([{ name: 'true sweep', x: TRUTH.chirp.t, y: TRUTH.chirp.f, colour: t.fg, dash: 'dashed' }]),
        ],
        {
          figure: fig,
          x: { label: 'time (s)', limits: [0, 1] },
          y: { label: 'frequency (Hz)', limits: [0, FS / 2] },
        },
      ),
    [view, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The STFT's window-length trade-off"
      purpose="A short window locates the click in time but smears every tone across frequency; a long one resolves the tones and blurs the click and the sweep. Δt · Δf stays fixed: the uncertainty principle."
      controls={
        <Select
          label="window length (samples)"
          value={L}
          options={[16, 32, 64, 128, 256]}
          onChange={(v) => set({ nperseg: v })}
        />
      }
      readouts={[
        { label: 'window Δt = L/fs', value: `${fmt((1000 * L) / FS, 1)} ms` },
        { label: 'bin spacing Δf = fs/L', value: `${fmt(FS / L, 1)} Hz` },
        { label: 'Δt · Δf', value: '1' },
      ]}
      caption="A linear chirp from 30 to 220 Hz, a 60 Hz tone in the first half, a 160 Hz tone from 0.35 s and a click at 0.75 s, at fs = 512 Hz. Spectrogram (omai-engine spectrogram, Hann window, 1/16 hop) in dB, clipped 50 dB below its peak. Step through the window lengths: at 16 samples the click is a sharp vertical line and the tones are wide bands; at 256 the tones are thin and the click spreads over half a second."
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.3} build={build} />
    </FigureFrame>
  )
}

// ── 2. Six views of one signal ────────────────────────────────────────────────────────────────────────────────────

const CWT_FREQS = range(60).map((i) => 10 + i * 4.1)
const REASSIGN_HOP = 4
const FRAME_TIMES = range(N / REASSIGN_HOP + 1).map((i) => (i * REASSIGN_HOP) / FS)

export function TimeFrequencyViewsFigure() {
  const { values, set } = useParams({ nperseg: 64, lag: 63, time: 15, omega0: 8 })
  const x = useMemo(() => testSignal(), [])
  const L = values.nperseg
  const { lag, time: tw, omega0 } = values
  const views = useMemo(() => {
    const sg = spectrogram(x, { fs: FS, nperseg: L, noverlap: L - L / 8, window: 'hann' })
    // Reassignment moves each STFT value off the grid: binned at the frame times and L + 1 frequencies (a 2L-point grid).
    const re = reassignedGrid(x, { sr: FS, nFft: L, hop: REASSIGN_HOP }, { times: FRAME_TIMES, bins: L + 1 })
    const sq = synchrosqueeze(x, { sr: FS, nFft: L, hop: REASSIGN_HOP })
    return {
      stft: { t: toFlat(sg.times), f: toFlat(sg.frequencies), z: decibelRows(sg.values) },
      re: { t: re.t, f: re.f, z: decibelRows(re.z) },
      sq: { t: toFlat(sq.times), f: toFlat(sq.frequencies), z: decibelRows(sq.values, 50, false) },
    }
  }, [x, L])
  const wv = useMemo(() => {
    // 256 bins over [0, fs/2); every second time sample shown.
    const plain = wignerVille(x, { fs: FS, n: 256 })
    const smooth = smoothedPseudoWignerVille(x, {
      fs: FS,
      n: 256,
      h: hann(lag, { sym: true }),
      g: hann(tw, { sym: true }),
    })
    return {
      t: toFlat(plain.times).filter((_, j) => j % 2 === 0),
      f: toFlat(plain.frequencies),
      plain: signedRows(plain.values, 2),
      smooth: signedRows(smooth.values, 2),
    }
  }, [x, lag, tw])
  const scal = useMemo(() => {
    // Complex Morlet ψ(t) = π^(−1/2) e^(−t²/2) e^(iω₀t) is cmor2-(ω₀/2π); scale a = (ω₀/2π) fs / f puts its peak at f.
    const c = omega0 / TAU
    const w = cwt(
      x,
      CWT_FREQS.map((f) => (c * FS) / f),
      `cmor2-${c.toFixed(6)}`,
      1 / FS,
    )
    return { t: range(N).map((i) => i / FS), z: decibelRows(absComplex(w.coefficients), 40, false) }
  }, [x, omega0])
  const raster = useCallback(
    (title: string, z: number[][], xs: readonly number[], ys: readonly number[], signed = false) =>
      (fig: Figure) =>
        cartesian(
          [
            heatmap(z, {
              x: xs,
              y: ys,
              smooth: 'cells',
              colourBar: false,
              ...(signed
                ? { ramp: 'rdbu', centre: 0, range: [-1, 1] as const, label: 'W / max' }
                : { ramp: 'blues', label: 'dB' }),
            }),
          ],
          {
            figure: fig,
            title,
            x: { label: 'time (s)', limits: [0, 1] },
            y: { label: 'frequency (Hz)', limits: [0, FS / 2] },
          },
        ),
    [],
  )
  const panels = useMemo(
    () => [
      raster('STFT (spectrogram)', views.stft.z, views.stft.t, views.stft.f),
      raster('Morlet CWT', scal.z, scal.t, CWT_FREQS),
      raster('Wigner–Ville', wv.plain, wv.t, wv.f, true),
      raster('smoothed pseudo Wigner–Ville', wv.smooth, wv.t, wv.f, true),
      raster('reassigned spectrogram', views.re.z, views.re.t, views.re.f),
      raster('synchrosqueezed STFT', views.sq.z, views.sq.t, views.sq.f),
    ],
    [raster, views, scal, wv],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="One signal, six time–frequency views"
      purpose="Each representation spends the same uncertainty differently: the STFT evenly, the wavelet transform by scale, the Wigner–Ville distribution not at all (perfect lines, plus interference between every pair of components), and reassignment and synchrosqueezing by moving energy onto the instantaneous frequency."
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · STFT family">
            <Select
              label="window length (samples)"
              value={L}
              options={[32, 64, 128]}
              onChange={(v) => set({ nperseg: v })}
            />
          </ControlPanel>
          <ControlPanel title="2 · Wigner–Ville smoothing" columns={2}>
            <Select
              label="lag window h (samples)"
              value={lag}
              options={[15, 31, 63, 127]}
              onChange={(v) => set({ lag: v })}
            />
            <Select
              label="time window g (samples)"
              value={tw}
              options={[3, 7, 15, 31]}
              onChange={(v) => set({ time: v })}
            />
          </ControlPanel>
          <ControlPanel title="3 · wavelet">
            <NumberField
              label="Morlet ω₀"
              value={omega0}
              onChange={(v) => set({ omega0: v })}
              min={4}
              max={16}
              step={0.5}
            />
          </ControlPanel>
        </div>
      }
      caption="The signal of the figure above. Top: spectrogram and complex Morlet CWT (dB, |W|, omai-engine cwt with cmor2-(ω₀/2π)). Middle: the Wigner–Ville distribution of the analytic signal and its smoothed pseudo form with Hann lag and time windows (omai-engine wignerVille, smoothedPseudoWignerVille), signed, normalised to a third of their peak and clipped: the plain one draws the chirp as a thin line but fills the plane between components with oscillating cross-terms; widen the windows to wash them out. Bottom: reassigned spectrogram and synchrosqueezed STFT (omai-engine reassignedSpectrogram, synchrosqueeze), sharp lines from the same windows as the spectrogram."
    >
      <div className="grid gap-2 lg:grid-cols-2">
        {panels.map((build, i) => (
          <ResponsiveChart key={i} className="min-w-0" aspect={360 / 230} narrowAspect={1.4} build={build} />
        ))}
      </div>
    </FigureFrame>
  )
}

// ── 3. Cross-terms between two atoms ──────────────────────────────────────────────────────────────────────────────

type Distribution = 'wvd' | 'pseudo' | 'smoothed'
const DISTRIBUTIONS: { value: Distribution; label: string }[] = [
  { value: 'wvd', label: 'Wigner–Ville' },
  { value: 'pseudo', label: 'pseudo (lag window 31)' },
  { value: 'smoothed', label: 'smoothed pseudo (31, 15)' },
]
const ATOM_BOX = chain(onGrid(0.01, 1), inBox([0.1, 0.9], [10, 120]))
const ATOM_LABELS = ['1', '2']

export function CrossTermFigure() {
  const t = useTokens()
  const { values, set } = useParams({ at: 0.3, af: 40, bt: 0.7, bf: 90, method: 'wvd' as Distribution })
  const { at, af, bt, bf, method } = values
  const fs = 256
  const n = 256
  const result = useMemo(() => {
    const atoms = [
      { t: at, f: af },
      { t: bt, f: bf },
    ]
    const x = range(n).map((i) => {
      const s = i / fs
      return atoms.reduce((acc, a) => acc + Math.exp(-0.5 * ((s - a.t) / 0.05) ** 2) * Math.cos(TAU * a.f * s), 0)
    })
    const opts = { fs, n: 128 }
    const w =
      method === 'wvd'
        ? wignerVille(x, opts)
        : method === 'pseudo'
          ? pseudoWignerVille(x, { ...opts, h: hann(31, { sym: true }) })
          : smoothedPseudoWignerVille(x, { ...opts, h: hann(31, { sym: true }), g: hann(15, { sym: true }) })
    return { t: toFlat(w.times), f: toFlat(w.frequencies), z: signedRows(w.values, 1, 1) }
  }, [at, af, bt, bf, method])
  const mid = { t: (at + bt) / 2, f: (af + bf) / 2 }
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          heatmap(result.z, {
            x: result.t,
            y: result.f,
            smooth: 'cells',
            ramp: 'rdbu',
            centre: 0,
            range: [-1, 1],
            label: 'W / max',
          }),
          points([
            {
              x: [at, bt],
              y: [af, bf],
              labels: ATOM_LABELS,
              symbol: 'none',
              labelOffset: [10, -10],
              labelColour: t.fg,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'time (s)', limits: [0, 1] },
          y: { label: 'frequency (Hz)', limits: [0, 128] },
        },
      ),
    [result, at, af, bt, bf, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Wigner–Ville cross-terms"
      purpose="The Wigner–Ville distribution is quadratic, so two components produce a third term at their midpoint, oscillating across the line joining them faster the farther apart they are; smoothing in lag and time averages it away and blurs the atoms."
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="atom 1" columns={2}>
            <NumberField label="time (s)" value={at} onChange={(v) => set({ at: v })} min={0.1} max={0.9} step={0.01} />
            <NumberField
              label="frequency (Hz)"
              value={af}
              onChange={(v) => set({ af: v })}
              min={10}
              max={120}
              step={1}
            />
          </ControlPanel>
          <ControlPanel title="atom 2" columns={2}>
            <NumberField label="time (s)" value={bt} onChange={(v) => set({ bt: v })} min={0.1} max={0.9} step={0.01} />
            <NumberField
              label="frequency (Hz)"
              value={bf}
              onChange={(v) => set({ bf: v })}
              min={10}
              max={120}
              step={1}
            />
          </ControlPanel>
          <Select label="distribution" value={method} options={DISTRIBUTIONS} onChange={(v) => set({ method: v })} />
        </div>
      }
      readouts={[
        { label: 'cross-term at', value: `${fmt(mid.t, 2)} s, ${fmt(mid.f, 0)} Hz` },
        { label: 'separation', value: `${fmt(Math.abs(at - bt), 2)} s, ${fmt(Math.abs(af - bf), 0)} Hz` },
      ]}
      caption="Two Gaussian atoms (width 50 ms) at fs = 256 Hz; drag either atom on the plane. Red and blue are positive and negative values. The interference term sits exactly half way between them and is as strong as the atoms; it oscillates perpendicular to the line joining them. Switch to the smoothed pseudo distribution: it vanishes, and the atoms grow."
    >
      <ResponsiveChart
        aspect={720 / 300}
        narrowAspect={1.2}
        build={build}
        overlay={
          <DraggablePoints
            points={[
              [at, af],
              [bt, bf],
            ]}
            onChange={(pts) => {
              const [p, q] = pts
              if (p && q) set({ at: p[0], af: p[1], bt: q[0], bf: q[1] })
            }}
            constrain={ATOM_BOX}
            labels={['atom 1: time and frequency', 'atom 2: time and frequency']}
          />
        }
      />
    </FigureFrame>
  )
}
