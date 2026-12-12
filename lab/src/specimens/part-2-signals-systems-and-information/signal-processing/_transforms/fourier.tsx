/**
 * "Fourier: from sums of sinusoids to the DFT": build a record from sinusoids and read its DFT; leakage and windows;
 * zero-padding (interpolation, not resolution); aliasing; and reconstruction by the inverse DFT. Transforms are
 * omai-engine's `fft` and `ifft`; spectra come from the page's `amplitudeSpectrum` helper.
 */
import { fft, ifft } from 'omai-engine/numerics/fourier'
import type { WindowSpec } from 'omai-engine/signal'
import { toFlat } from 'omai-engine/tensor'
import { cartesian, lines, points, referenceLines } from 'omai-render/charts'
import { extentOf, type Figure, padRange } from 'omai-render/figure'
import {
  chain,
  ControlPanel,
  DraggableLine,
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  onGrid,
  ResponsiveChart,
  Select,
  Toggle,
  useParams,
  useTokens,
} from 'omai-render/react'
import { useCallback, useMemo } from 'react'
import { useHeldRange } from '@lab/kit/plot/data'
import { amplitudeSpectrum, db, fmt, range, stems } from './common'

const TAU = 2 * Math.PI

type WindowName = 'rectangular' | 'hann' | 'hamming' | 'blackman' | 'flattop'
const WINDOWS: { value: WindowName; label: string }[] = [
  { value: 'rectangular', label: 'rectangular' },
  { value: 'hann', label: 'Hann' },
  { value: 'hamming', label: 'Hamming' },
  { value: 'blackman', label: 'Blackman' },
  { value: 'flattop', label: 'flat top' },
]

type Tone = { amp: number; freq: number; phase: number }

/** x[n] = Σ A cos(2πfn + φ) at real-valued n. */
const sumAt = (tones: readonly Tone[], t: number) =>
  tones.reduce((s, c) => s + c.amp * Math.cos(TAU * c.freq * t + c.phase), 0)

/** Squared magnitudes |X_k|² of a complex spectrum given as parallel parts. */
const power = (z: { re: number[]; im: number[] }) => z.re.map((r, k) => r * r + (z.im[k] ?? 0) ** 2)

// ── 1. A record built from sinusoids, and its DFT ─────────────────────────────────────────────────────────────────

const AMP_BOX = chain(onGrid(0.001, 0.01), inBox([0, 0.5], [0, 1.5]))
const PHASE_BOX = chain(onGrid(0.001, 0.01), inBox([0, 0.5], [-Math.PI, Math.PI]))
const LABELS = ['1', '2', '3']

/** The visible labels 1, 2, 3 beside the sinusoids' handles (the handles' own labels are for screen readers). */
const handleLabels = (x: readonly number[], y: readonly number[], colour: string) =>
  points([{ x, y, labels: LABELS, symbol: 'none', labelOffset: [8, -10], labelColour: colour }])

export function SinusoidsToDftFigure() {
  const t = useTokens()
  const { values, set } = useParams({
    n: 64,
    window: 'rectangular' as WindowName,
    pad: 1,
    snap: false as boolean,
    amps: [1, 0.6, 0],
    freqs: [0.086, 0.203, 0.35],
    phases: [0, 1.2, -0.8],
  })
  const { n, window, pad, snap, amps, freqs, phases } = values
  const raw: Tone[] = useMemo(
    () => amps.map((amp, i) => ({ amp, freq: freqs[i] ?? 0, phase: phases[i] ?? 0 })),
    [amps, freqs, phases],
  )
  const tones = raw.map((c) => ({ ...c, freq: snap ? Math.round(c.freq * n) / n : c.freq }))
  const key = JSON.stringify(tones)
  const x = useMemo(() => {
    const ts = JSON.parse(key) as Tone[]
    return range(n).map((i) => sumAt(ts, i))
  }, [key, n])
  const fine = useMemo(() => {
    const ts = JSON.parse(key) as Tone[]
    const tt = Array.from({ length: 8 * n + 1 }, (_, i) => i / 8)
    return { t: tt, y: tt.map((s) => sumAt(ts, s)) }
  }, [key, n])
  const dft = useMemo(() => amplitudeSpectrum(x, window, 1), [x, window])
  const padded = useMemo(() => amplitudeSpectrum(x, window, pad), [x, window, pad])
  const shown = useMemo(() => {
    const top = Math.max(...dft.amp)
    const keep = dft.amp.map((a) => a > 1e-3 * top)
    return {
      f: dft.f.filter((_, k) => keep[k]),
      phase: dft.phase.filter((_, k) => keep[k]),
    }
  }, [dft])
  const parseval = useMemo(() => {
    const X = fft(x)
    return {
      time: x.reduce((s, v) => s + v * v, 0),
      freq: power({ re: toFlat(X.re), im: toFlat(X.im) }).reduce((a, b) => a + b, 0) / n,
    }
  }, [x, n])
  const replaced = (list: readonly number[], i: number, v: number) => list.map((u, j) => (j === i ? v : u))
  const buildTime = useCallback(
    (fig: Figure) => {
      const s = stems(range(n), x)
      return cartesian(
        [
          lines([
            { name: 'Σ A cos(2πft + φ)', x: fine.t, y: fine.y, colour: t.muted, width: 1 },
            { x: s.x, y: s.y, colour: t.tab0, width: 1.5 },
          ]),
          points([{ name: 'x[n]', x: range(n), y: x, colour: t.tab0, size: 5 }]),
        ],
        { figure: fig, x: { label: 'sample n', limits: [0, n] }, y: { label: 'x[n]', limits: [-3, 3] } },
      )
    },
    [n, x, fine, t],
  )
  const buildAmp = useCallback(
    (fig: Figure) => {
      const s = stems(dft.f, dft.amp)
      return cartesian(
        [
          lines([
            { name: 'zero-padded DFT', x: padded.f, y: padded.amp, colour: t.tab1 },
            { x: s.x, y: s.y, colour: t.tab0, width: 1.5 },
          ]),
          points([{ name: '|X_k|', x: dft.f, y: dft.amp, colour: t.tab0, size: 5 }]),
          handleLabels(freqs, amps, t.fg),
        ],
        {
          figure: fig,
          x: { label: 'frequency (cycles/sample)', limits: [0, 0.5] },
          y: { label: 'amplitude', limits: [0, 1.7] },
        },
      )
    },
    [dft, padded, freqs, amps, t],
  )
  const buildPhase = useCallback(
    (fig: Figure) => {
      const s = stems(shown.f, shown.phase)
      return cartesian(
        [
          lines([{ x: s.x, y: s.y, colour: t.tab0, width: 1.5 }]),
          points([{ name: 'arg X_k', x: shown.f, y: shown.phase, colour: t.tab0, size: 5 }]),
          handleLabels(freqs, phases, t.fg),
        ],
        {
          figure: fig,
          x: { label: 'frequency (cycles/sample)', limits: [0, 0.5] },
          y: { label: 'phase (rad)', limits: [-3.5, 3.5] },
        },
      )
    },
    [shown, freqs, phases, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A sum of sinusoids and its DFT"
      purpose="The DFT of N samples measures the record against N/2 + 1 sinusoids whose frequencies are whole numbers of cycles per record; a component between two of them leaks into every bin."
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · record" columns={4}>
            <Select label="samples N" value={n} options={[32, 64, 128]} onChange={(v) => set({ n: v })} />
            <Select label="window" value={window} options={WINDOWS} onChange={(v) => set({ window: v })} />
            <Select label="zero-padding ×" value={pad} options={[1, 2, 4, 8, 16]} onChange={(v) => set({ pad: v })} />
            <Toggle label="snap frequencies to DFT bins" value={snap} onChange={(v) => set({ snap: v })} />
          </ControlPanel>
          {raw.map((c, i) => (
            <ControlPanel key={i} title={`${i + 2} · sinusoid ${i + 1}`} columns={3}>
              <NumberField
                label="amplitude A"
                value={c.amp}
                onChange={(v) => set({ amps: replaced(amps, i, v) })}
                min={0}
                max={1.5}
                step={0.01}
              />
              <NumberField
                label="frequency f (cycles/sample)"
                value={c.freq}
                onChange={(v) => set({ freqs: replaced(freqs, i, v) })}
                min={0}
                max={0.5}
                step={0.001}
              />
              <NumberField
                label="phase φ (rad)"
                value={c.phase}
                onChange={(v) => set({ phases: replaced(phases, i, v) })}
                min={-Math.PI}
                max={Math.PI}
                step={0.01}
              />
            </ControlPanel>
          ))}
        </div>
      }
      readouts={[
        ...tones.map((c, i) => ({ label: `f·N, sinusoid ${LABELS[i]}`, value: fmt(c.freq * n, 2) })),
        { label: 'Parseval: Σ x²', value: fmt(parseval.time, 4) },
        { label: 'Parseval: Σ |X|² / N', value: fmt(parseval.freq, 4) },
      ]}
      caption="x[n] = Σ A cos(2πfn + φ). Drag a dot on the amplitude spectrum to move a sinusoid in frequency and amplitude, or on the phase panel to set its phase; the fields hold the same values. Stems are the N-point DFT scaled so a sinusoid on a bin reads A; the curve is the zero-padded DFT, samples of the DTFT between the bins. Turn on snapping, or set f·N to a whole number: the leakage disappears. A window trades it for a wider peak."
    >
      <div className="flex flex-col gap-1">
        <ResponsiveChart aspect={720 / 220} narrowAspect={1.6} build={buildTime} />
        <ResponsiveChart
          aspect={720 / 260}
          narrowAspect={1.4}
          build={buildAmp}
          overlay={
            <DraggablePoints
              points={raw.map((c): [number, number] => [c.freq, c.amp])}
              onChange={(pts) => set({ freqs: pts.map((p) => p[0]), amps: pts.map((p) => p[1]) })}
              constrain={AMP_BOX}
              labels={LABELS.map((l) => `sinusoid ${l}: frequency and amplitude`)}
            />
          }
        />
        <ResponsiveChart
          aspect={720 / 200}
          narrowAspect={1.6}
          build={buildPhase}
          overlay={
            <DraggablePoints
              points={raw.map((c): [number, number] => [c.freq, c.phase])}
              onChange={(pts) => set({ freqs: pts.map((p) => p[0]), phases: pts.map((p) => p[1]) })}
              constrain={PHASE_BOX}
              labels={LABELS.map((l) => `sinusoid ${l}: frequency and phase`)}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}

// ── 2. Leakage and the window ─────────────────────────────────────────────────────────────────────────────────────

type LeakWindow = 'rectangular' | 'hann' | 'hamming' | 'blackman' | 'blackmanharris' | 'flattop' | 'kaiser'
const ALL_WINDOWS: readonly { value: LeakWindow; label: string; spec: WindowSpec }[] = [
  { value: 'rectangular', label: 'rectangular', spec: 'rectangular' },
  { value: 'hann', label: 'Hann', spec: 'hann' },
  { value: 'hamming', label: 'Hamming', spec: 'hamming' },
  { value: 'blackman', label: 'Blackman', spec: 'blackman' },
  { value: 'blackmanharris', label: 'Blackman–Harris', spec: 'blackmanharris' },
  { value: 'flattop', label: 'flat top', spec: 'flattop' },
  { value: 'kaiser', label: 'Kaiser β = 8.6', spec: ['kaiser', 8.6] },
]
const LEAK_OPTIONS = ALL_WINDOWS.map(({ value, label }) => ({ value, label }))

export function LeakageFigure() {
  const t = useTokens()
  const { values, set } = useParams({ offset: 0.5, gap: 6, level: -50, window: 'rectangular' as LeakWindow })
  const N = 64
  const { offset, gap, level } = values
  const spec = (ALL_WINDOWS.find((w) => w.value === values.window) ?? ALL_WINDOWS[0]!).spec
  const k1 = 10 + offset
  const k2 = k1 + gap
  const x = useMemo(
    () => range(N).map((i) => Math.cos((TAU * k1 * i) / N) + 10 ** (level / 20) * Math.cos((TAU * k2 * i) / N + 0.7)),
    [k1, k2, level],
  )
  const dft = useMemo(() => amplitudeSpectrum(x, spec, 1), [x, spec])
  const dtft = useMemo(() => amplitudeSpectrum(x, spec, 32), [x, spec])
  const view = useMemo(
    () => ({
      bins: dft.f.map((f) => f * N),
      db: dft.amp.map((a) => db(a)),
      fineBins: dtft.f.map((f) => f * N),
      fineDb: dtft.amp.map((a) => db(a)),
    }),
    [dft, dtft],
  )
  const peak = Math.max(...view.db.slice(8, 14))
  const nearWeak = Math.round(k2)
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          referenceLines({ x: [{ value: k2, label: 'weak tone' }] }, { colour: t.muted }),
          lines([{ name: 'DTFT (zero-padded)', x: view.fineBins, y: view.fineDb, colour: t.tab1 }]),
          points([{ name: 'DFT samples', x: view.bins, y: view.db, colour: t.tab0, size: 5 }]),
        ],
        {
          figure: fig,
          x: { label: 'frequency (DFT bins, k = fN)', limits: [0, 32] },
          y: { label: 'amplitude (dB)', limits: [-120, 5] },
        },
      ),
    [k2, view, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Leakage and the window"
      purpose="A tone that does not complete a whole number of cycles in the record spreads into every bin; the window sets how fast that leakage falls off, and with it whether a weak tone nearby is visible."
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · tones" columns={3}>
            <NumberField
              label="strong tone: bins past k = 10"
              value={offset}
              onChange={(v) => set({ offset: v })}
              min={0}
              max={1}
              step={0.01}
            />
            <NumberField
              label="weak tone: bins above the strong one"
              value={gap}
              onChange={(v) => set({ gap: v })}
              min={1.5}
              max={12}
              step={0.1}
            />
            <NumberField
              label="weak tone level (dB)"
              value={level}
              onChange={(v) => set({ level: v })}
              min={-90}
              max={-10}
              step={1}
            />
          </ControlPanel>
          <Select label="window" value={values.window} options={LEAK_OPTIONS} onChange={(v) => set({ window: v })} />
        </div>
      }
      readouts={[
        { label: 'strong tone: cycles in record', value: fmt(k1, 2) },
        { label: 'largest DFT sample', value: `${fmt(peak, 2)} dB` },
        { label: 'scalloping loss', value: `${fmt(-peak, 2)} dB` },
        { label: 'weak tone: true level', value: `${level} dB` },
        { label: `DFT at bin ${nearWeak}`, value: `${fmt(view.db[nearWeak] ?? Number.NaN, 1)} dB` },
      ]}
      caption="N = 64 samples of a unit tone at 10 + offset bins plus a weak tone higher up. Dots: the 64-point DFT; curve: the same record zero-padded ×32 (the DTFT). Drag the line to move the strong tone between bins: with the rectangular window, a half-bin offset drops its largest DFT sample by 3.9 dB and leakage at −40 dB buries a −50 dB neighbour; Blackman–Harris or Kaiser show it at the cost of a wider main lobe."
    >
      <ResponsiveChart
        aspect={720 / 280}
        narrowAspect={1.4}
        build={build}
        overlay={
          <DraggableLine
            axis="x"
            value={k1}
            onChange={(v) => set({ offset: Math.min(1, Math.max(0, v - 10)) })}
            min={10}
            max={11}
            step={0.01}
            label="strong tone"
          />
        }
      />
    </FigureFrame>
  )
}

// ── 3. Zero-padding interpolates; a longer record resolves ────────────────────────────────────────────────────────

export function ZeroPaddingFigure() {
  const t = useTokens()
  const { values, set } = useParams({ sep: 0.012, n: 64, pad: 1 })
  const { sep, n, pad } = values
  const f1 = 0.2
  const f2 = f1 + sep
  const x = useMemo(() => range(n).map((i) => Math.cos(TAU * f1 * i) + Math.cos(TAU * f2 * i + 1)), [n, f2])
  const s = useMemo(() => amplitudeSpectrum(x, 'hann', pad), [x, pad])
  const dft = useMemo(() => amplitudeSpectrum(x, 'hann', 1), [x])
  // Resolved: a dip of at least 3 dB between the two peaks of the finely padded spectrum.
  const resolved = useMemo(() => {
    const fine = amplitudeSpectrum(x, 'hann', 64)
    const between = fine.f.map((f, k) => [f, fine.amp[k] ?? 0] as const).filter(([f]) => f >= f1 && f <= f2)
    const first = between[0]
    const last = between[between.length - 1]
    if (between.length < 3 || !first || !last) return false
    const ends = Math.min(first[1], last[1])
    const lowest = Math.min(...between.map(([, a]) => a))
    return db(lowest) < db(ends) - 3
  }, [x, f2])
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          referenceLines({ x: [f1, f2] }, { colour: t.muted }),
          lines([{ name: `DFT, ${n * pad} points`, x: s.f, y: s.amp, colour: t.tab1, markers: pad <= 4 }]),
          points([{ name: 'N-point DFT', x: dft.f, y: dft.amp, colour: t.tab0, size: 6 }]),
        ],
        {
          figure: fig,
          x: { label: 'frequency (cycles/sample)', limits: [0.12, 0.3] },
          y: { label: 'amplitude (Hann)', limits: [0, 1.2] },
        },
      ),
    [f2, n, pad, s, dft, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Zero-padding interpolates; a longer record resolves"
      purpose="Padding the record with zeros samples the same DTFT more finely, so peaks look smoother but never separate; only more data (a larger N) narrows the main lobe, to about 2/N cycles per sample under a Hann window."
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · two tones">
            <NumberField
              label="separation Δf (cycles/sample)"
              value={sep}
              onChange={(v) => set({ sep: v })}
              min={0.002}
              max={0.05}
              step={0.001}
            />
          </ControlPanel>
          <ControlPanel title="2 · analysis" columns={2}>
            <Select label="record length N" value={n} options={[32, 64, 128, 256]} onChange={(v) => set({ n: v })} />
            <Select
              label="zero-padding ×"
              value={pad}
              options={[1, 2, 4, 8, 16, 32]}
              onChange={(v) => set({ pad: v })}
            />
          </ControlPanel>
        </div>
      }
      readouts={[
        { label: 'Hann main lobe 4/N', value: fmt(4 / n, 4) },
        { label: 'separation', value: fmt(sep, 4) },
        { label: 'resolved (3 dB dip)', value: resolved ? 'yes' : 'no' },
      ]}
      caption="Two unit tones at 0.2 and 0.2 + Δf cycles/sample, Hann window. Raise the padding at N = 64 with Δf = 0.012: the curve gets smoother but keeps one peak. Double N instead: two peaks appear once Δf exceeds about 2/N."
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}

// ── 4. Aliasing ───────────────────────────────────────────────────────────────────────────────────────────────────

const FS = 10

/** The frequency in [0, fs/2] that a sinusoid at f is indistinguishable from after sampling at fs. */
const alias = (f: number, fs: number) => Math.abs(f - fs * Math.round(f / fs))

const FOLDS = [5, 10, 15, 20, 25].map((v) => ({
  value: v,
  label: v === 5 ? 'fs/2' : v % 10 === 5 ? `${v / 5}fs/2` : `${v / 10}fs`,
}))

export function AliasingFigure() {
  const t = useTokens()
  const { values, set } = useParams({ f: 7, alias: true as boolean })
  const { f } = values
  const fa = alias(f, FS)
  const fine = useMemo(() => {
    const tt = Array.from({ length: 1501 }, (_, i) => (i / 1500) * 1.5)
    // f = m fs + r with |r| ≤ fs/2: the samples are those of cos(2π|r|t ± φ), the sign of φ that of r.
    const r = f - FS * Math.round(f / FS)
    const sign = r < 0 ? -1 : 1
    return {
      t: tt,
      y: tt.map((s) => Math.cos(TAU * f * s + 0.4)),
      a: tt.map((s) => Math.cos(TAU * fa * s + 0.4 * sign)),
    }
  }, [f, fa])
  const samples = useMemo(() => {
    const tt = range(16).map((i) => i / FS)
    return { t: tt, y: tt.map((s) => Math.cos(TAU * f * s + 0.4)) }
  }, [f])
  const folding = useMemo(() => {
    const g = Array.from({ length: 501 }, (_, i) => (i / 500) * 25)
    return { f: g, a: g.map((v) => alias(v, FS)) }
  }, [])
  const buildTime = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'x(t)', x: fine.t, y: fine.y, colour: t.tab0, width: 1 },
            ...(values.alias ? [{ name: 'alias', x: fine.t, y: fine.a, colour: t.tab1, dash: 'dashed' as const }] : []),
          ]),
          points([{ name: 'samples x(n/fs)', x: samples.t, y: samples.y, colour: t.fg, size: 7 }]),
        ],
        { figure: fig, x: { label: 'time (s)', limits: [0, 1.5] }, y: { label: 'x(t)', limits: [-1.3, 1.3] } },
      ),
    [fine, samples, values.alias, t],
  )
  const buildFold = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          referenceLines({ x: FOLDS }, { colour: t.muted }),
          lines([{ name: 'apparent frequency', x: folding.f, y: folding.a, colour: t.tab2 }]),
          points([{ name: 'this sinusoid', x: [f], y: [fa], colour: t.fg, size: 9 }]),
        ],
        {
          figure: fig,
          x: { label: 'true frequency f (Hz)', limits: [0, 25] },
          y: { label: 'apparent frequency (Hz)', limits: [0, 5.5] },
        },
      ),
    [folding, f, fa, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Aliasing: frequencies fold at Nyquist"
      purpose="Sampled at fs, the sinusoids at f and at |f − k fs| for every integer k give the same samples, so a frequency above fs/2 shows up folded back into [0, fs/2]."
      controls={
        <>
          <NumberField
            label="true frequency f (Hz)"
            value={f}
            onChange={(v) => set({ f: v })}
            min={0}
            max={25}
            step={0.05}
          />
          <Toggle label="the alias f_a" value={values.alias} onChange={(v) => set({ alias: v })} />
        </>
      }
      readouts={[
        { label: 'fs', value: `${FS} Hz` },
        { label: 'Nyquist fs/2', value: `${FS / 2} Hz` },
        { label: 'apparent frequency', value: `${fmt(fa, 2)} Hz` },
      ]}
      caption="cos(2πft + 0.4) sampled at 10 Hz. Drag the line on the lower panel past 5 Hz: the samples (dots) stop following the fast curve and trace the slower alias (dashed) instead, at the frequency the sawtooth reads off. At f = 10 Hz the samples are constant."
    >
      <div className="flex flex-col gap-1">
        <ResponsiveChart aspect={720 / 260} narrowAspect={1.4} build={buildTime} />
        <ResponsiveChart
          aspect={720 / 220}
          narrowAspect={1.6}
          build={buildFold}
          overlay={
            <DraggableLine axis="x" value={f} onChange={(v) => set({ f: v })} min={0} max={25} step={0.05} label="f" />
          }
        />
      </div>
    </FigureFrame>
  )
}

// ── 5. The inverse DFT, term by term ──────────────────────────────────────────────────────────────────────────────

type ShapeName = 'square' | 'saw' | 'pulse' | 'mix'
const SHAPES: { value: ShapeName; label: string }[] = [
  { value: 'square', label: 'square wave' },
  { value: 'saw', label: 'sawtooth' },
  { value: 'pulse', label: 'narrow pulse' },
  { value: 'mix', label: 'three sinusoids' },
]
type Order = 'low' | 'large'
const ORDERS: { value: Order; label: string }[] = [
  { value: 'low', label: 'lowest frequencies first' },
  { value: 'large', label: 'largest coefficients first' },
]

export function InverseDftFigure() {
  const t = useTokens()
  const { values, set } = useParams({ shape: 'square' as ShapeName, order: 'low' as Order, k: 4 })
  const N = 128
  const { shape, order, k } = values
  const x = useMemo(
    () =>
      range(N).map((i) => {
        const u = i / N
        if (shape === 'square') return u < 0.5 ? 1 : -1
        if (shape === 'saw') return 2 * u - 1
        if (shape === 'pulse') return Math.abs(u - 0.5) < 0.03 ? 1 : 0
        return Math.cos(TAU * 3 * u) + 0.5 * Math.cos(TAU * 11 * u + 1) + 0.25 * Math.cos(TAU * 30 * u)
      }),
    [shape],
  )
  const X = useMemo(() => {
    const z = fft(x)
    return { re: toFlat(z.re), im: toFlat(z.im) }
  }, [x])
  const kept = useMemo(() => {
    // Bins 0 … N/2 ranked; each kept bin brings its mirror N − k so the inverse stays real.
    const mag = (j: number) => Math.hypot(X.re[j] ?? 0, X.im[j] ?? 0)
    const half = range(N / 2 + 1)
    const ranked = order === 'low' ? half : [...half].sort((a, b) => mag(b) - mag(a))
    const chosen = new Set(ranked.slice(0, k + 1))
    const keep = (j: number) => chosen.has(j <= N / 2 ? j : N - j)
    const y = toFlat(ifft({ re: X.re.map((v, j) => (keep(j) ? v : 0)), im: X.im.map((v, j) => (keep(j) ? v : 0)) }).re)
    const p = power(X)
    const energy = p.reduce((a, b) => a + b, 0)
    const keptEnergy = p.reduce((s, v, j) => s + (keep(j) ? v : 0), 0)
    return { set: chosen, y, fraction: keptEnergy / energy }
  }, [X, order, k])
  const mags = useMemo(
    () => range(N / 2 + 1).map((j) => (Math.hypot(X.re[j] ?? 0, X.im[j] ?? 0) * (j === 0 ? 1 : 2)) / N),
    [X],
  )
  const keptBins = useMemo(() => range(N / 2 + 1).filter((j) => kept.set.has(j)), [kept])
  const droppedBins = useMemo(() => range(N / 2 + 1).filter((j) => !kept.set.has(j)), [kept])
  const rmse = Math.sqrt(x.reduce((s, v, i) => s + (v - (kept.y[i] ?? 0)) ** 2, 0) / N)
  const vRange = useHeldRange(padRange(extentOf([...x, ...kept.y]) ?? [-1, 1], 0.05), shape)
  const aRange = useMemo(() => padRange(extentOf([0, ...mags]) ?? [0, 1], 0.05), [mags])
  const buildSignal = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'x[n]', x: range(N), y: x, colour: t.muted },
            { name: 'inverse DFT of the kept bins', x: range(N), y: kept.y, colour: t.tab0 },
          ]),
        ],
        { figure: fig, x: { label: 'sample n', limits: [0, N - 1] }, y: { label: 'x[n]', limits: vRange } },
      ),
    [x, kept, vRange, t],
  )
  const buildBins = useCallback(
    (fig: Figure) => {
      const dropped = stems(
        droppedBins,
        droppedBins.map((j) => mags[j] ?? 0),
      )
      const keptStalks = stems(
        keptBins,
        keptBins.map((j) => mags[j] ?? 0),
      )
      return cartesian(
        [
          lines([
            { name: 'dropped', x: dropped.x, y: dropped.y, colour: t.muted, width: 1.5 },
            { x: keptStalks.x, y: keptStalks.y, colour: t.tab0, width: 1.5 },
          ]),
          points([{ name: 'kept', x: keptBins, y: keptBins.map((j) => mags[j] ?? 0), colour: t.tab0, size: 5 }]),
        ],
        {
          figure: fig,
          x: { label: 'bin k (cycles per record)', limits: [0, 64] },
          y: { label: 'amplitude', limits: aRange },
        },
      )
    },
    [keptBins, droppedBins, mags, aRange, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The inverse DFT, term by term"
      purpose="The inverse DFT writes the record as a sum of its N sinusoids; keeping only some bins gives the best approximation from those frequencies, and the overshoot at a jump (Gibbs) does not shrink as more are added, it only narrows."
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · signal">
            <Select label="signal" value={shape} options={SHAPES} onChange={(v) => set({ shape: v })} />
          </ControlPanel>
          <ControlPanel title="2 · inverse DFT" columns={2}>
            <Select label="which bins" value={order} options={ORDERS} onChange={(v) => set({ order: v })} />
            <NumberField
              label="bins kept (each with its mirror)"
              value={k}
              onChange={(v) => set({ k: v })}
              min={0}
              max={64}
              step={1}
              integer
            />
          </ControlPanel>
        </div>
      }
      readouts={[
        { label: 'bins kept', value: `${kept.set.size} of ${N / 2 + 1}` },
        { label: 'energy kept', value: `${fmt(100 * kept.fraction, 2)} %` },
        { label: 'rms error', value: fmt(rmse, 4) },
      ]}
      caption="N = 128. Step the bins kept with the arrows: the square wave's partial sums ring at the jumps with an overshoot near 9 % of the jump however many bins are kept. Order by size on the three sinusoids: three bins reconstruct them exactly. With every bin kept the inverse DFT returns x to rounding."
    >
      <div className="flex flex-col gap-1">
        <ResponsiveChart aspect={720 / 290} narrowAspect={1.4} build={buildSignal} />
        <ResponsiveChart aspect={720 / 220} narrowAspect={1.6} build={buildBins} />
      </div>
    </FigureFrame>
  )
}
