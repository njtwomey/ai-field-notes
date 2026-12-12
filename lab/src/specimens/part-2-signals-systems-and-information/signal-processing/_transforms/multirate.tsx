/**
 * "Sampling, aliasing and multirate": sampling and sinc reconstruction, decimation with and without the anti-alias
 * filter, interpolation by zero insertion and low-pass filtering, and the polyphase form of a decimating filter.
 * Everything signal-processing is omai-engine's (`sincInterpolate`, `decimate`, `resamplePoly`, `firwin`, `polyphase`,
 * `upfirdn`, `convolve`).
 */
import { convolve } from 'omai-engine/numerics/convolution'
import { structure, type StructureEdge, type StructureNode } from 'omai-engine/scene'
import { decimate, firwin, polyphase, resamplePoly, sincInterpolate, upfirdn } from 'omai-engine/signal'
import { toFlat } from 'omai-engine/tensor'
import { cartesian, lines, points, referenceLines } from 'omai-render/charts'
import { extentOf, type Figure, padRange } from 'omai-render/figure'
import {
  Choice,
  ControlPanel,
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  StructureView,
  Toggle,
  useParams,
  useTokens,
} from 'omai-render/react'
import { useCallback, useMemo } from 'react'
import { useHeldRange } from '@lab/kit/plot/data'
import { amplitudeSpectrum, db, fmt, range, rows, stems } from './common'

const TAU = 2 * Math.PI
const LINES = [
  { f: 1.3, a: 1, phase: 0 },
  { f: 3.1, a: 0.6, phase: 1 },
]
const x0 = (t: number) => LINES.reduce((s, l) => s + l.a * Math.sin(TAU * l.f * t + l.phase), 0)

// ── 1. Sampling and sinc reconstruction ───────────────────────────────────────────────────────────────────────────

const T_REC = 4
const FINE = range(801).map((i) => (i / 800) * T_REC)
const TRUTH = FINE.map(x0)

export function SamplingFigure() {
  const tk = useTokens()
  const { values, set } = useParams({ fs: 9, recon: true as boolean, images: true as boolean })
  const { fs, recon: showRecon, images: showImages } = values
  const samples = useMemo(() => {
    const n = Math.floor(T_REC * fs) + 1
    const t = range(n).map((i) => i / fs)
    return { t, y: t.map(x0) }
  }, [fs])
  const recon = useMemo(() => toFlat(sincInterpolate(samples.y, fs, FINE)), [samples, fs])
  const interior = FINE.map((t, i) => [t, i] as const).filter(([t]) => t > 1 && t < 3)
  const rms = Math.sqrt(
    interior.reduce((s, [, i]) => s + ((recon[i] ?? 0) - (TRUTH[i] ?? 0)) ** 2, 0) / interior.length,
  )
  const images = useMemo(() => {
    const out: { f: number; a: number }[] = []
    for (const l of LINES)
      for (let k = -4; k <= 4; k++)
        for (const f of [k * fs + l.f, k * fs - l.f])
          if (f > 0 && f < 20 && Math.abs(f - l.f) > 1e-9) out.push({ f, a: l.a })
    return out
  }, [fs])
  const buildTime = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'x(t)', x: FINE, y: TRUTH, colour: tk.muted, width: 1, opacity: 0.7 },
            ...(showRecon ? [{ name: 'sinc reconstruction', x: FINE, y: recon, colour: tk.tab0 }] : []),
          ]),
          points([{ name: 'samples', x: samples.t, y: samples.y, colour: tk.fg, size: 6 }]),
        ],
        { figure: fig, x: { label: 'time (s)', limits: [0, T_REC] }, y: { label: 'x(t)', limits: [-2.2, 2.2] } },
      ),
    [samples, recon, showRecon, tk],
  )
  const buildSpectrum = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          referenceLines({ x: [{ value: fs, label: 'fs' }] }, { colour: tk.muted, dash: 'dashed' }),
          lines([
            {
              name: 'spectrum of x',
              ...stems(
                LINES.map((l) => l.f),
                LINES.map((l) => l.a),
              ),
              colour: tk.tab0,
              width: 3,
            },
            ...(showImages && images.length > 0
              ? [
                  {
                    name: 'images k fs ± f',
                    ...stems(
                      images.map((s) => s.f),
                      images.map((s) => s.a),
                    ),
                    colour: tk.tab1,
                    dash: 'dashed' as const,
                  },
                ]
              : []),
          ]),
        ],
        { figure: fig, x: { label: 'frequency (Hz)', limits: [0, 20] }, y: { label: 'amplitude', limits: [0, 1.2] } },
      ),
    [fs, images, showImages, tk],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Sampling and sinc reconstruction"
      purpose="Samples at fs determine a signal whose spectrum lies below fs/2: the sinc series Σ x[n] sinc(fs t − n) rebuilds it between the samples. Below twice the highest frequency, a spectral image falls inside [0, fs/2] and the reconstruction is a different signal."
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · sampling" columns={3}>
            <NumberField
              label="sampling rate fs (Hz)"
              value={fs}
              onChange={(v) => set({ fs: v })}
              min={2}
              max={16}
              step={0.1}
            />
            <Toggle label="sinc reconstruction" value={showRecon} onChange={(v) => set({ recon: v })} />
            <Toggle label="spectral images" value={showImages} onChange={(v) => set({ images: v })} />
          </ControlPanel>
        </div>
      }
      readouts={[
        { label: 'Nyquist fs/2', value: `${fmt(fs / 2, 2)} Hz` },
        { label: 'needed: fs > 2 × 3.1', value: '6.2 Hz' },
        { label: 'rms error on [1, 3] s', value: fmt(rms, 3) },
      ]}
      caption="x(t) = sin(2π·1.3t) + 0.6 sin(2π·3.1t + 1) sampled for 4 s; reconstruction by omai-engine's sincInterpolate (Whittaker–Shannon). Drag the Nyquist line fs/2 on the spectrum below 3.1 Hz: the image of the 3.1 Hz line at fs − 3.1 Hz enters the band and the reconstruction follows it. The finite record leaves errors near both ends even at high fs."
    >
      <div className="flex flex-col gap-1">
        <ResponsiveChart aspect={720 / 260} narrowAspect={1.5} build={buildTime} />
        <ResponsiveChart
          aspect={720 / 200}
          narrowAspect={1.8}
          build={buildSpectrum}
          overlay={
            <DraggableLine
              axis="x"
              value={fs / 2}
              onChange={(v) => set({ fs: Math.round(Math.min(16, Math.max(2, 2 * v)) * 10) / 10 })}
              min={1}
              max={8}
              step={0.05}
              label="fs/2"
              colour={tk.tab0}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}

// ── 2. Decimation ─────────────────────────────────────────────────────────────────────────────────────────────────

const DECIMATE_NODES: StructureNode[] = [
  { id: 'x', label: '$x[n]$', role: 'input', look: { shape: 'circle' } },
  { id: 'h', label: 'low-pass\n$H(z)$, edge $0.8 f_s/2q$', role: 'operation' },
  { id: 'd', label: '$\\downarrow q$', role: 'operation' },
  { id: 'y', label: '$y[m]$', role: 'output', look: { shape: 'circle' } },
]
const DECIMATE_EDGES: StructureEdge[] = [
  { from: 'x', to: 'h', directed: true },
  { from: 'h', to: 'd', directed: true },
  { from: 'd', to: 'y', directed: true },
]
const DECIMATE = structure('dataflow', DECIMATE_NODES, DECIMATE_EDGES, { direction: 'right' })

const FS_DEC = 1000
const N_DEC = 1024
const X_DEC = range(N_DEC).map(
  (i) => Math.sin((TAU * 40 * i) / FS_DEC) + 0.8 * Math.sin((TAU * 310 * i) / FS_DEC + 0.5),
)
const SX_DEC = amplitudeSpectrum(X_DEC, 'blackmanharris', 1)

export function DecimationFigure() {
  const tk = useTokens()
  const { values, set } = useParams({ q: 4, filter: true as boolean })
  const { q, filter } = values
  const y = useMemo(() => (filter ? toFlat(decimate(X_DEC, q)) : X_DEC.filter((_, i) => i % q === 0)), [q, filter])
  const sy = useMemo(() => amplitudeSpectrum(y, 'blackmanharris', q), [y, q])
  const fsy = FS_DEC / q
  const alias = Math.abs(310 - fsy * Math.round(310 / fsy))
  const buildSpectrum = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          referenceLines({ x: [{ value: fsy / 2, label: 'new Nyquist' }] }, { colour: tk.muted, dash: 'dashed' }),
          lines([
            {
              name: 'input',
              x: SX_DEC.f.map((v) => v * FS_DEC),
              y: SX_DEC.amp.map((v) => db(v)),
              colour: tk.muted,
              width: 1,
              opacity: 0.7,
            },
            { name: `output (fs/${q})`, x: sy.f.map((v) => v * fsy), y: sy.amp.map((v) => db(v)), colour: tk.tab0 },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'frequency (Hz)', limits: [0, FS_DEC / 2] },
          y: { label: 'amplitude (dB)', limits: [-100, 5] },
        },
      ),
    [sy, fsy, q, tk],
  )
  const buildTime = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'input',
              x: range(N_DEC).map((i) => (1000 * i) / FS_DEC),
              y: X_DEC,
              colour: tk.muted,
              width: 1,
              opacity: 0.45,
            },
          ]),
          points([
            {
              name: 'output samples',
              x: range(y.length).map((i) => (1000 * i * q) / FS_DEC),
              y,
              colour: tk.tab0,
              size: 5,
            },
          ]),
        ],
        { figure: fig, x: { label: 'time (ms)', limits: [0, 100] }, y: { label: 'value', limits: [-2, 2] } },
      ),
    [y, q, tk],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Decimation, with and without the anti-alias filter"
      purpose="Keeping every q-th sample lowers the Nyquist frequency to fs/2q; anything above it folds down unless a low-pass removes it first."
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · decimation" columns={2}>
            <NumberField
              label="decimation factor q"
              value={q}
              onChange={(v) => set({ q: v })}
              min={2}
              max={8}
              step={1}
              integer
            />
            <Toggle label="anti-alias filter" value={filter} onChange={(v) => set({ filter: v })} />
          </ControlPanel>
        </div>
      }
      readouts={[
        { label: 'new rate', value: `${fmt(fsy, 1)} Hz` },
        { label: 'new Nyquist', value: `${fmt(fsy / 2, 1)} Hz` },
        { label: '310 Hz would alias to', value: 310 < fsy / 2 ? 'no alias' : `${fmt(alias, 1)} Hz` },
      ]}
      caption="A 40 Hz tone and a 310 Hz tone at 1 kHz, decimated by q with omai-engine's decimate (Chebyshev I, zero phase) or by keeping every q-th sample. With the filter off and q ≥ 2, the 310 Hz line reappears at its alias; with it on, it is removed before it can fold."
    >
      <div className="flex flex-col gap-1">
        <StructureView
          structure={DECIMATE}
          layout="layered"
          direction="right"
          frame={false}
          chrome={false}
          details={false}
          zoomControls={false}
        />
        <ResponsiveChart aspect={720 / 260} narrowAspect={1.5} build={buildSpectrum} />
        <ResponsiveChart aspect={720 / 200} narrowAspect={1.8} build={buildTime} />
      </div>
    </FigureFrame>
  )
}

// ── 3. Interpolation ──────────────────────────────────────────────────────────────────────────────────────────────

const N_INT = 64
const X_INT = range(N_INT).map((i) => Math.sin((TAU * 3 * i) / N_INT) + 0.4 * Math.sin((TAU * 11 * i) / N_INT))

export function InterpolationFigure() {
  const tk = useTokens()
  const { values, set } = useParams({ L: 3 })
  const L = values.L
  const stuffed = useMemo(() => range(N_INT * L).map((j) => (j % L === 0 ? (X_INT[j / L] ?? 0) : 0)), [L])
  const interp = useMemo(() => toFlat(resamplePoly(X_INT, L, 1)), [L])
  const s1 = useMemo(() => amplitudeSpectrum(stuffed, 'rectangular', 1), [stuffed])
  const s2 = useMemo(() => amplitudeSpectrum(interp, 'rectangular', 1), [interp])
  const tt = useMemo(() => range(N_INT * L).map((j) => j / L), [L])
  const buildTime = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'zero-stuffed', ...stems(tt, stuffed), colour: tk.muted, width: 1, opacity: 0.7 },
            { name: 'interpolated', x: tt, y: interp, colour: tk.tab0, markers: true },
          ]),
          points([{ name: 'input', x: range(N_INT), y: X_INT, colour: tk.fg, size: 7 }]),
        ],
        {
          figure: fig,
          x: { label: 'input sample index', limits: [0, 32] },
          y: { label: 'value', limits: [-1.6, 1.6] },
        },
      ),
    [tt, stuffed, interp, tk],
  )
  const buildSpectrum = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          referenceLines({ x: [{ value: 0.5, label: 'input Nyquist' }] }, { colour: tk.muted, dash: 'dashed' }),
          lines([
            {
              name: 'zero-stuffed (images)',
              x: s1.f.map((v) => v * L),
              y: s1.amp.map((v) => db(v * L)),
              colour: tk.tab1,
            },
            { name: 'interpolated', x: s2.f.map((v) => v * L), y: s2.amp.map((v) => db(v)), colour: tk.tab0 },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'frequency (cycles per input sample)', limits: [0, L / 2] },
          y: { label: 'amplitude (dB)', limits: [-80, 5] },
        },
      ),
    [s1, s2, L, tk],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Interpolation: zero insertion, then a low-pass"
      purpose="Inserting L − 1 zeros between samples raises the rate but copies the spectrum L − 1 times (images); a low-pass at the old Nyquist removes the images and fills the zeros with interpolated values."
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · interpolation" columns={1}>
            <NumberField
              label="interpolation factor L"
              value={L}
              onChange={(v) => set({ L: v })}
              min={2}
              max={6}
              step={1}
              integer
            />
          </ControlPanel>
        </div>
      }
      caption="64 samples of two tones, upsampled by L. Stems: the zero-stuffed sequence (scaled by L in the spectrum); curve: omai-engine's resamplePoly(x, L, 1), whose polyphase FIR does both steps at once. The spectrum of the zero-stuffed signal repeats every input-rate cycle; the interpolated one keeps only the first copy."
    >
      <div className="flex flex-col gap-1">
        <ResponsiveChart aspect={720 / 240} narrowAspect={1.6} build={buildTime} />
        <ResponsiveChart aspect={720 / 240} narrowAspect={1.6} build={buildSpectrum} />
      </div>
    </FigureFrame>
  )
}

// ── 4. Polyphase decimation ───────────────────────────────────────────────────────────────────────────────────────

const BRANCH_OPTIONS = [2, 3, 4].map((value) => ({ value, label: String(value) }))
const X_POLY = range(240).map((i) => Math.sin(i * 0.07) + 0.5 * Math.sin(i * 0.9 + 1) + 0.3 * Math.cos(i * 2.1))

export function PolyphaseFigure() {
  const tk = useTokens()
  const { values, set } = useParams({ M: 3, taps: 36 })
  const { M, taps } = values
  const h = useMemo(() => toFlat(firwin(taps, 1 / M)), [taps, M])
  const E = useMemo(() => rows(polyphase(h, M)), [h, M])
  const check = useMemo(() => {
    const direct = toFlat(upfirdn(h, X_POLY, { down: M }))
    // Branch k filters the input delayed by k and kept every M-th sample: uₖ[m] = x[mM − k].
    const out = new Float64Array(direct.length)
    E.forEach((e, k) => {
      const u = range(Math.ceil((X_POLY.length + k) / M)).map((m) => X_POLY[m * M - k] ?? 0)
      const yk = toFlat(convolve(u, e))
      for (let m = 0; m < out.length; m++) out[m] = (out[m] ?? 0) + (yk[m] ?? 0)
    })
    return { gap: Math.max(...direct.map((v, i) => Math.abs(v - (out[i] ?? 0)))) }
  }, [h, E, M])
  const hRange = useHeldRange(padRange(extentOf([0, ...h]) ?? [-0.1, 0.5], 0.05), String(M))
  const build = useCallback(
    (fig: Figure) => {
      const colours = [tk.tab0, tk.tab1, tk.tab2, tk.tab3]
      return cartesian(
        [
          lines(
            E.map((e, b) => ({
              ...stems(
                e.map((_, p) => p * M + b),
                e,
              ),
              colour: colours[b] ?? tk.tab0,
              width: 1.5,
            })),
          ),
          points(
            E.map((e, b) => ({
              name: `E${b}`,
              x: e.map((_, p) => p * M + b),
              y: e,
              colour: colours[b] ?? tk.tab0,
              size: 5,
            })),
          ),
        ],
        { figure: fig, x: { label: 'tap index n', limits: [-1, taps] }, y: { label: 'h[n]', limits: hRange } },
      )
    },
    [E, M, taps, hRange, tk],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Polyphase decimation"
      purpose="A filter followed by ↓M computes M − 1 outputs it then throws away; splitting h into M branches Eₖ[p] = h[pM + k], each run at the low rate on its own phase of the input, gives the same outputs for 1/M of the multiplications."
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · filter" columns={2}>
            <Choice
              label="branches M (decimation factor)"
              value={M}
              options={BRANCH_OPTIONS}
              onChange={(v) => set({ M: v })}
            />
            <NumberField
              label="prototype taps"
              value={taps}
              onChange={(v) => set({ taps: v })}
              min={12}
              max={60}
              step={1}
              integer
            />
          </ControlPanel>
        </div>
      }
      readouts={[
        { label: 'multiplies per output, direct', value: taps * M },
        { label: 'polyphase', value: taps },
        { label: 'max |direct − polyphase|', value: check.gap.toExponential(1) },
      ]}
      caption="The prototype is omai-engine's firwin(taps, 1/M); colours mark the branch each tap belongs to (omai-engine's polyphase). The output of upfirdn (filter, then keep every M-th sample) and the sum of the M low-rate branch filters agree to rounding."
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
