/**
 * "Denoising: Wiener, Savitzky–Golay, median, wavelet thresholding": the same noisy test function cleaned by each
 * method, scored against the known clean signal; and detection of a known pulse by the matched filter. The denoisers
 * are omai-engine's (`wiener`, `savgolFilter`, `image.medianFilter`, `waveletDenoise`; the spectral Wiener filter is
 * the page's composition on `nonCausalWiener`), and so is the matched filter.
 */
import { ndtri } from 'omai-engine/numerics/special'
import { image, matchedFilter, savgolFilter, waveletDenoise, wiener } from 'omai-engine/signal'
import { item, toFlat } from 'omai-engine/tensor'
import { cartesian, lines, points, referenceLines } from 'omai-render/charts'
import { extentOf, type Figure, padRange } from 'omai-render/figure'
import {
  ControlPanel,
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  Select,
  useParams,
  useTokens,
  useHeldRange,
} from 'omai-render/react'
import { useCallback, useMemo } from 'react'
import { slot } from '@lab/kit/plot/data'
import { spectralWiener, testFunction, type TestFunctionName } from '../_shared/compute'
import { fmt, noise, range, snrDb } from './common'

const N = 1024
const SIGNALS: { value: TestFunctionName; label: string }[] = [
  { value: 'doppler', label: 'Doppler' },
  { value: 'blocks', label: 'blocks' },
  { value: 'bumps', label: 'bumps' },
  { value: 'heavisine', label: 'HeaviSine' },
]

type WaveletName = 'haar' | 'db2' | 'db4' | 'db8'
type Shrink = 'soft' | 'hard'

const METHODS = ['spectral Wiener', 'local Wiener', 'Savitzky–Golay', 'median', 'wavelet shrinkage'] as const

/** |z| above this standard-normal quantile happens with probability p (two-sided), so a fraction p of samples is hit. */
const quantile = (p: number): number => (p <= 0 ? Number.POSITIVE_INFINITY : item(ndtri(1 - p / 2)))

export function DenoisingFigure() {
  const t = useTokens()
  const { values, set } = useParams({
    signal: 'doppler' as TestFunctionName,
    sigma: 0.3,
    impulses: 0,
    sgHalf: 10,
    order: 3,
    half: 4,
    wavelet: 'db4' as WaveletName,
    mode: 'soft' as Shrink,
  })
  const { signal: kind, sigma, impulses, wavelet, mode } = values
  const window = 2 * values.sgHalf + 1
  const kernel = 2 * values.half + 1
  const order = Math.min(values.order, window - 1)
  const clean = useMemo(() => testFunction(kind, N), [kind])
  const noisy = useMemo(() => {
    const w = noise('denoising', N, 1)
    const u = noise('denoising-impulses', N, 1)
    const q = quantile(impulses)
    return clean.map((v, i) => {
      const ui = u[i] ?? 0
      return v + sigma * (w[i] ?? 0) + (Math.abs(ui) > q ? 4 * Math.sign(ui) : 0)
    })
  }, [clean, sigma, impulses])
  const out = useMemo(
    () => [
      spectralWiener(noisy, sigma * sigma, 9),
      toFlat(wiener(noisy, kernel)),
      toFlat(savgolFilter(noisy, window, order)),
      toFlat(image.medianFilter(noisy, kernel, { mode: 'nearest' })),
      toFlat(waveletDenoise(noisy, { wavelet, mode, method: 'VisuShrink', levels: 6 })),
    ],
    [noisy, sigma, kernel, window, order, wavelet, mode],
  )
  const snrIn = snrDb(clean, noisy)
  const snr = useMemo(() => out.map((y) => snrDb(clean, y)), [clean, out])
  const time = useMemo(() => range(N).map((i) => i / N), [])
  const yRange = useHeldRange(padRange(extentOf([...clean, ...noisy]) ?? [-3, 3], 0.04), kind)
  const panel = useCallback(
    (fig: Figure, title: string, layers: Parameters<typeof cartesian>[0]) =>
      cartesian(layers, {
        figure: fig,
        title,
        x: { label: 't', limits: [0, 1] },
        y: { label: 'value', limits: yRange },
      }),
    [yRange],
  )
  const buildInput = useCallback(
    (fig: Figure) =>
      panel(fig, 'noisy input', [
        lines([
          { name: 'noisy', x: time, y: noisy, colour: t.muted, width: 1 },
          { name: 'clean', x: time, y: clean, colour: t.fg },
        ]),
      ]),
    [panel, time, noisy, clean, t],
  )
  const builders = useMemo(
    () =>
      out.map(
        (o, i) => (fig: Figure) =>
          panel(fig, `${METHODS[i]}: ${fmt(snr[i] ?? Number.NaN, 1)} dB`, [
            lines([
              { name: 'clean', x: time, y: clean, colour: t.muted },
              { name: METHODS[i], x: time, y: o, colour: slot(t, i) },
            ]),
          ]),
      ),
    [out, snr, panel, time, clean, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Five denoisers on one known signal"
      purpose="Linear smoothers (Wiener, Savitzky–Golay) trade noise for blur at jumps; the median keeps jumps and removes impulses; wavelet shrinkage keeps the few large coefficients that carry both jumps and smooth parts, so it adapts to the signal."
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · data" columns={3}>
            <Select
              label="clean signal (Donoho–Johnstone)"
              value={kind}
              options={SIGNALS}
              onChange={(v) => set({ signal: v })}
            />
            <NumberField
              label="Gaussian noise sd σ"
              value={sigma}
              onChange={(v) => set({ sigma: v })}
              min={0.05}
              max={1}
              step={0.01}
            />
            <NumberField
              label="impulse fraction (±4)"
              value={impulses}
              onChange={(v) => set({ impulses: v })}
              min={0}
              max={0.1}
              step={0.005}
            />
          </ControlPanel>
          <ControlPanel title="2 · methods" columns={3}>
            <NumberField
              label="Savitzky–Golay half-width h (window 2h + 1)"
              value={values.sgHalf}
              onChange={(v) => set({ sgHalf: v })}
              min={2}
              max={30}
              step={1}
              integer
            />
            <NumberField
              label="Savitzky–Golay order"
              value={values.order}
              onChange={(v) => set({ order: v })}
              min={1}
              max={6}
              step={1}
              integer
            />
            <NumberField
              label="median / local Wiener half-width (window 2h + 1)"
              value={values.half}
              onChange={(v) => set({ half: v })}
              min={1}
              max={15}
              step={1}
              integer
            />
            <Select
              label="wavelet"
              value={wavelet}
              options={['haar', 'db2', 'db4', 'db8'] as const}
              onChange={(v) => set({ wavelet: v })}
            />
            <Select
              label="threshold"
              value={mode}
              options={['soft', 'hard'] as const}
              onChange={(v) => set({ mode: v })}
            />
          </ControlPanel>
        </div>
      }
      readouts={[
        { label: 'SNR, input', value: `${fmt(snrIn, 1)} dB` },
        ...METHODS.map((name, i) => ({ label: `SNR, ${name}`, value: `${fmt(snr[i] ?? Number.NaN, 1)} dB` })),
      ]}
      caption="Each Donoho–Johnstone test function (unit variance, n = 1024) plus Gaussian noise of sd σ and optional ±4 impulses. Spectral Wiener: the gain max(0, 1 − nσ²/P̃) with the true σ² and the periodogram smoothed over 9 bins (omai-engine nonCausalWiener); local Wiener: wiener (scipy's); Savitzky–Golay: savgolFilter; median: image.medianFilter with edge repetition; wavelet: waveletDenoise over 6 levels with the universal threshold (VisuShrink). Add impulses: every linear method smears them; the median removes them. On blocks, Savitzky–Golay rounds the steps that the Haar wavelet keeps."
    >
      <div className="grid gap-2 lg:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={360 / 210} narrowAspect={1.5} build={buildInput} />
        {builders.map((build, i) => (
          <ResponsiveChart key={METHODS[i]} className="min-w-0" aspect={360 / 210} narrowAspect={1.5} build={build} />
        ))}
      </div>
    </FigureFrame>
  )
}

// ── Detection: the matched filter ─────────────────────────────────────────────────────────────────────────────────

const TEMPLATE = range(40).map((i) => Math.sin((2 * Math.PI * 3 * i) / 40) * Math.sin((Math.PI * i) / 40))
const ARRIVALS = [150, 420, 700]
const NORM = Math.sqrt(TEMPLATE.reduce((a, b) => a + b * b, 0))

export function MatchedFilterFigure() {
  const t = useTokens()
  const { values, set } = useParams({ sigma: 1.2, threshold: 4 })
  const { sigma, threshold } = values
  const n = 900
  const x = useMemo(() => {
    const v = [...noise('matched', n, sigma)]
    for (const a of ARRIVALS) TEMPLATE.forEach((u, k) => (v[a + k] = (v[a + k] ?? 0) + u))
    return v
  }, [sigma])
  // Σ_k s[k] x[i + k] / ‖s‖ at every start i (the last 39 overlap the record's end only partly), in units of σ.
  const y = useMemo(
    () =>
      toFlat(matchedFilter(x, TEMPLATE, 'full'))
        .slice(TEMPLATE.length - 1)
        .map((v) => v / NORM / sigma),
    [x, sigma],
  )
  const peaks = useMemo(
    () =>
      range(n).filter((i) => {
        const yi = y[i] ?? Number.NEGATIVE_INFINITY
        return (
          yi > threshold && (y[i - 1] ?? Number.NEGATIVE_INFINITY) <= yi && yi > (y[i + 1] ?? Number.NEGATIVE_INFINITY)
        )
      }),
    [y, threshold],
  )
  const hits = peaks.filter((p) => ARRIVALS.some((a) => Math.abs(p - a) <= 3))
  const xRange = useHeldRange(padRange(extentOf(x) ?? [-1, 1], 0.04))
  const buildInput = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          referenceLines({ x: ARRIVALS }, { colour: t.muted }),
          lines([{ name: 'x[n]', x: range(n), y: x, colour: t.muted, width: 1 }]),
        ],
        { figure: fig, x: { label: 'sample n', limits: [0, n] }, y: { label: 'x[n]', limits: xRange } },
      ),
    [x, xRange, t],
  )
  const buildOutput = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'matched-filter output', x: range(n), y, colour: t.tab0 }]),
          points([{ name: 'detections', x: peaks, y: peaks.map((p) => y[p] ?? 0), colour: t.fg, size: 7 }]),
        ],
        { figure: fig, x: { label: 'sample n', limits: [0, n] }, y: { label: 'output / σ', limits: [-5, 9] } },
      ),
    [y, peaks, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The matched filter finds a known pulse in noise"
      purpose="Correlating with the template is the linear filter with the largest output SNR in white noise: the peak height is √E/σ, E the template energy, however the noise looks sample by sample."
      controls={
        <NumberField
          label="noise sd σ"
          value={sigma}
          onChange={(v) => set({ sigma: v })}
          min={0.2}
          max={3}
          step={0.05}
        />
      }
      readouts={[
        { label: 'expected peak √E/σ', value: fmt(NORM / sigma, 2) },
        { label: 'detections', value: String(peaks.length) },
        { label: 'true arrivals found', value: `${hits.length} of ${ARRIVALS.length}` },
        { label: 'false alarms', value: String(peaks.length - hits.length) },
      ]}
      caption="A 40-sample windowed sinusoid (E ≈ 10) arrives at samples 150, 420 and 700 in white noise. The lower panel is omai-engine matchedFilter's output divided by ‖s‖σ, so the noise has unit sd. Drag the threshold line: lower catches more pulses and more false alarms; at σ = 1.2 the pulses are invisible in the input but stand at about 2.6 sd in the output."
    >
      <div className="flex flex-col gap-1">
        <ResponsiveChart aspect={720 / 200} narrowAspect={1.6} build={buildInput} />
        <ResponsiveChart
          aspect={720 / 240}
          narrowAspect={1.4}
          build={buildOutput}
          overlay={
            <DraggableLine
              axis="y"
              value={threshold}
              onChange={(v) => set({ threshold: v })}
              min={0}
              max={8}
              step={0.1}
              label="threshold"
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
