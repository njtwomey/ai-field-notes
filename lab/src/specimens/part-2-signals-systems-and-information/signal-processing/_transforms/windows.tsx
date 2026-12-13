/**
 * "Windows and the leakage trade-off": each window's shape and spectrum, with its main-lobe width and peak side lobe
 * measured by omai-engine's `windowMetrics` against the values Harris (1978) states, and the trade-off across the
 * windows.
 */
import { coherentGain, enbw, getWindow, type WindowSpec, windowMetrics } from 'omai-engine/signal'
import { rfft } from 'omai-engine/numerics/fourier'
import { absComplex, toFlat } from 'omai-engine/tensor'
import { cartesian, lines, points, referenceLines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'
import { useCallback, useMemo } from 'react'
import { amplitudeSpectrum, db, fmt, range } from './common'

const N = 64
const PAD = 32

type WindowKey =
  | 'rectangular'
  | 'hann'
  | 'hamming'
  | 'blackman'
  | 'blackmanharris'
  | 'nuttall'
  | 'flattop'
  | 'bartlett'
  | 'triangular'
  | 'cosine'
  | 'kaiser'
  | 'gaussian'
  | 'tukey'

/** A window's parameters (only the Kaiser, Gaussian and Tukey windows read theirs). */
type Shape = { beta: number; std: number; alpha: number }
const DEFAULT_SHAPE: Shape = { beta: 8.6, std: 16, alpha: 0.5 }

/**
 * The windows of the page: the omai-engine `getWindow` specification of each, and the main-lobe width (bins, null to
 * null) and peak side lobe (dB) that Harris (1978) states at the default parameter (none for the Gaussian, whose
 * figures depend on σ).
 */
const WINDOWS: readonly {
  key: WindowKey
  name: string
  spec: (p: Shape) => WindowSpec
  mainLobeWidth?: number
  sideLobeDb?: number
}[] = [
  { key: 'rectangular', name: 'Rectangular', spec: () => 'boxcar', mainLobeWidth: 2, sideLobeDb: -13.3 },
  { key: 'hann', name: 'Hann', spec: () => 'hann', mainLobeWidth: 4, sideLobeDb: -31.5 },
  { key: 'hamming', name: 'Hamming', spec: () => 'hamming', mainLobeWidth: 4, sideLobeDb: -42.6 },
  { key: 'blackman', name: 'Blackman', spec: () => 'blackman', mainLobeWidth: 6, sideLobeDb: -58.1 },
  { key: 'blackmanharris', name: 'Blackman–Harris', spec: () => 'blackmanharris', mainLobeWidth: 8, sideLobeDb: -92 },
  { key: 'nuttall', name: 'Nuttall', spec: () => 'nuttall', mainLobeWidth: 8, sideLobeDb: -96.5 },
  { key: 'flattop', name: 'Flat top', spec: () => 'flattop', mainLobeWidth: 10, sideLobeDb: -91.5 },
  { key: 'bartlett', name: 'Bartlett', spec: () => 'bartlett', mainLobeWidth: 4, sideLobeDb: -26.5 },
  { key: 'triangular', name: 'Triangular', spec: () => 'triang', mainLobeWidth: 3.9, sideLobeDb: -26.5 },
  { key: 'cosine', name: 'Cosine (sine)', spec: () => 'cosine', mainLobeWidth: 3, sideLobeDb: -23 },
  { key: 'kaiser', name: 'Kaiser', spec: (p) => ['kaiser', p.beta], mainLobeWidth: 5.8, sideLobeDb: -63.3 },
  { key: 'gaussian', name: 'Gaussian', spec: (p) => ['gaussian', p.std] },
  {
    key: 'tukey',
    name: 'Tukey (tapered cosine)',
    spec: (p) => ['tukey', p.alpha],
    mainLobeWidth: 2.66,
    sideLobeDb: -15.1,
  },
]
const OPTIONS = WINDOWS.map((e) => ({ value: e.key, label: e.name }))
const entryOf = (key: WindowKey) => WINDOWS.find((e) => e.key === key) ?? WINDOWS[0]!

/** A periodic window of N samples. */
const windowOf = (key: WindowKey, shape: Shape): number[] => toFlat(getWindow(entryOf(key).spec(shape), N, true))

/** The window's spectrum in dB, 0 at DC, over bins −16 … 16 from a DFT zero-padded ×PAD. */
function spectrumDb(w: number[]) {
  const total = w.reduce((a, b) => a + b, 0)
  const X = toFlat(absComplex(rfft(w, N * PAD))).map((v) => v / total)
  const keep = X.map((_, k) => k / PAD).filter((b) => b <= 16)
  const bins = [...keep.map((b) => -b).reverse(), ...keep.slice(1)]
  const levels = [...keep.map((_, i) => db(X[i] ?? 0)).reverse(), ...keep.slice(1).map((_, i) => db(X[i + 1] ?? 0))]
  return { bins, levels }
}

export function WindowFigure() {
  const t = useTokens()
  const { values, set } = useParams({ key: 'hann' as WindowKey, beta: 8.6, std: 8, alpha: 0.5 })
  const { key, beta, std, alpha } = values
  const entry = entryOf(key)
  const w = useMemo(() => windowOf(key, { beta, std, alpha }), [key, beta, std, alpha])
  const m = useMemo(() => ({ ...windowMetrics(w, PAD), ...spectrumDb(w) }), [w])
  const rect = useMemo(() => spectrumDb(range(N).map(() => 1)), [])
  const buildShape = useCallback(
    (fig: Figure) =>
      cartesian([lines([{ name: entry.name, x: range(N), y: w, colour: t.tab0, markers: true }])], {
        figure: fig,
        x: { label: 'sample n', limits: [0, N] },
        y: { label: 'w[n]', limits: [0, 1.05] },
      }),
    [entry.name, w, t],
  )
  const buildSpectrum = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          referenceLines(
            {
              x: [-m.mainLobeWidth / 2, { value: m.mainLobeWidth / 2, label: 'first null' }],
              y: [{ value: m.sidelobeLevel, label: 'peak side lobe' }],
            },
            { colour: t.muted },
          ),
          lines([
            { name: 'rectangular', x: rect.bins, y: rect.levels, colour: t.muted, width: 1 },
            { name: entry.name, x: m.bins, y: m.levels, colour: t.tab0 },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'frequency (bins)', limits: [-16, 16] },
          y: { label: 'gain (dB, 0 at the peak)', limits: [-140, 5] },
        },
      ),
    [m, rect, entry.name, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A window's shape and its spectrum"
      purpose="A window that tapers smoothly to zero has side lobes that fall fast, so little leakage reaches distant bins, but its main lobe is wider, so two close tones blur together; Harris (1978) tabulates both numbers for every window."
      controls={
        <>
          <Select label="window" value={key} options={OPTIONS} onChange={(v) => set({ key: v })} />
          {key === 'kaiser' && (
            <NumberField label="Kaiser β" value={beta} onChange={(v) => set({ beta: v })} min={0} max={20} step={0.1} />
          )}
          {key === 'gaussian' && (
            <NumberField
              label="Gaussian σ (samples)"
              value={std}
              onChange={(v) => set({ std: v })}
              min={2}
              max={32}
              step={0.5}
            />
          )}
          {key === 'tukey' && (
            <NumberField
              label="Tukey α"
              value={alpha}
              onChange={(v) => set({ alpha: v })}
              min={0}
              max={1}
              step={0.01}
            />
          )}
        </>
      }
      readouts={[
        { label: 'main lobe, measured (null to null)', value: `${fmt(m.mainLobeWidth, 2)} bins` },
        { label: 'peak side lobe, measured', value: `${fmt(m.sidelobeLevel, 1)} dB` },
        { label: 'coherent gain', value: fmt(coherentGain(w), 3) },
        { label: 'noise bandwidth', value: `${fmt(enbw(w), 2)} bins` },
        {
          label: 'main lobe, Harris',
          value: entry.mainLobeWidth === undefined ? 'depends on σ' : `${entry.mainLobeWidth} bins`,
        },
        {
          label: 'side lobe, Harris',
          value: entry.sideLobeDb === undefined ? 'depends on σ' : `${entry.sideLobeDb} dB`,
        },
      ]}
      caption={`Periodic windows of N = ${N} samples (omai-engine getWindow), spectra by a DFT zero-padded ×${PAD} and normalised to 0 dB at DC; the main lobe, side lobe, coherent gain and noise bandwidth are omai-engine windowMetrics, coherentGain and enbw. The rectangular window's spectrum is drawn in grey for comparison. The measured values use the current parameter; Harris's are at the default (Kaiser β = 8.6, Tukey α = 0.5), so they agree there.`}
    >
      <div className="grid gap-2 lg:grid-cols-[1fr_1.8fr]">
        <ResponsiveChart className="min-w-0" aspect={0.92} narrowAspect={1.2} build={buildShape} />
        <ResponsiveChart className="min-w-0" aspect={1.66} narrowAspect={1.2} narrowBelow={420} build={buildSpectrum} />
      </div>
    </FigureFrame>
  )
}

export function TradeOffFigure() {
  const t = useTokens()
  const { values, set } = useParams({ key: 'blackman' as WindowKey, gap: 8 })
  const { key, gap } = values
  const pick = entryOf(key)
  const listed = WINDOWS.filter((e) => e.mainLobeWidth !== undefined && e.sideLobeDb !== undefined)
  // A strong tone half way between bins and one 60 dB down, seen through the highlighted window.
  const x = useMemo(
    () =>
      range(N).map(
        (i) => Math.cos((2 * Math.PI * 10.5 * i) / N) + 1e-3 * Math.cos((2 * Math.PI * (10.5 + gap) * i) / N),
      ),
    [gap],
  )
  const w = useMemo(() => windowOf(key, DEFAULT_SHAPE), [key])
  const s = useMemo(
    () =>
      amplitudeSpectrum(
        x.map((v, i) => v * (w[i] ?? 0)),
        'rectangular',
        16,
      ),
    [x, w],
  )
  const sr = useMemo(() => amplitudeSpectrum(x, 'rectangular', 16), [x])
  const norm = w.reduce((a, b) => a + b, 0) / N
  const buildTrade = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([
            {
              name: 'windows',
              x: listed.map((e) => e.mainLobeWidth ?? Number.NaN),
              y: listed.map((e) => e.sideLobeDb ?? Number.NaN),
              labels: listed.map((e) => e.name),
              colour: t.muted,
              size: 8,
            },
          ]),
          ...(pick.mainLobeWidth !== undefined && pick.sideLobeDb !== undefined
            ? [points([{ name: pick.name, x: [pick.mainLobeWidth], y: [pick.sideLobeDb], colour: t.fg, size: 12 }])]
            : []),
        ],
        {
          figure: fig,
          x: { label: 'main-lobe width (bins, null to null)', limits: [1.5, 10.5] },
          y: { label: 'peak side lobe (dB)', limits: [-100, -5] },
        },
      ),
    [listed, pick, t],
  )
  const buildSpectrum = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          referenceLines({ x: [{ value: 10.5 + gap, label: 'weak tone' }] }, { colour: t.muted }),
          lines([
            { name: 'rectangular', x: sr.f.map((f) => f * N), y: sr.amp.map((a) => db(a)), colour: t.muted },
            { name: pick.name, x: s.f.map((f) => f * N), y: s.amp.map((a) => db(a / norm)), colour: t.tab0 },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'frequency (bins)', limits: [0, 32] },
          y: { label: 'amplitude (dB)', limits: [-120, 5] },
        },
      ),
    [gap, sr, s, norm, pick.name, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The trade-off across the windows"
      purpose="Lower side lobes cost a wider main lobe: no window is best at both, so the choice depends on whether the weak component sits far from a strong one (low side lobes win) or close to it (a narrow main lobe wins)."
      controls={
        <>
          <Select label="highlight" value={key} options={OPTIONS} onChange={(v) => set({ key: v })} />
          <NumberField
            label="weak tone: bins above the strong one"
            value={gap}
            onChange={(v) => set({ gap: v })}
            min={1}
            max={12}
            step={0.25}
          />
        </>
      }
      readouts={[{ label: pick.name, value: `${pick.mainLobeWidth ?? '—'} bins, ${pick.sideLobeDb ?? '—'} dB` }]}
      caption="Left: each window's main-lobe width and peak side-lobe level as Harris (1978) states them. Right: a unit tone at 10.5 bins and a tone 60 dB weaker above it, under the rectangular window (grey) and the highlighted one (omai-engine getWindow at its default parameter). Move the weak tone close: Blackman–Harris loses it inside its main lobe; move it far: the rectangular window buries it in leakage."
    >
      <div className="grid gap-2 lg:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={360 / 280} narrowAspect={1.2} build={buildTrade} />
        <ResponsiveChart className="min-w-0" aspect={360 / 280} narrowAspect={1.2} build={buildSpectrum} />
      </div>
    </FigureFrame>
  )
}
