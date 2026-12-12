/**
 * "Coherence between two signals": a coupled pair (an AR(2) input x and y = gain · lowpass(x delayed) + noise, from
 * `spectral-data.ts`) analysed with omai-engine's Welch `csd`, `coherence` and `welch`; the cross-spectrum's phase
 * gives the delay and the coherence the share of y's power that x explains, both against their exact values.
 */
import { coherence, csd, welch } from 'omai-engine/signal'
import { imag, real, toFlat } from 'omai-engine/tensor'
import { cartesian, lines, points, referenceLines } from 'omai-render/charts'
import { extentOf, type Figure, padRange } from 'omai-render/figure'
import {
  Choice,
  ControlPanel,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  Toggle,
  useParams,
  useTokens,
} from 'omai-render/react'
import { useCallback, useMemo } from 'react'
import { useHeldRange } from '@lab/kit/plot/data'
import { coherenceThreshold, coupledPair, crossSpectralDelay } from './spectral-data'

const db = (v: number) => 10 * Math.log10(Math.max(v, 1e-30))
const SAMPLES = [512, 1024, 2048, 4096, 8192].map((value) => ({ value, label: String(value) }))
const SEGMENTS = [16, 32, 64, 128, 256, 512, 1024].map((value) => ({ value, label: String(value) }))
const X_AXIS = { label: 'frequency (cycles per sample)', limits: [0, 0.5] as [number, number] }
const OVERLAPS = [0, 50].map((value) => ({ value, label: `${value}` }))

export function CoherenceSpecimen() {
  const tk = useTokens()
  const { values, set } = useParams({
    radius: 0.9,
    frequency: 0.1,
    n: 2048,
    delay: 5,
    gain: 1,
    noise: 1,
    nperseg: 128,
    overlap: 50,
    truth: true as boolean,
    threshold: true as boolean,
  })
  const { radius, frequency, n, delay, gain, noise, nperseg, overlap } = values
  const data = useMemo(
    () => coupledPair('coherence', { n, radius, frequency, delay, gain, noise }),
    [n, radius, frequency, delay, gain, noise],
  )
  const est = useMemo(() => {
    const { x, y } = data
    const L = Math.min(nperseg, n)
    const noverlap = Math.floor((L * overlap) / 100)
    const o = { nperseg: L, noverlap }
    const pxy = csd(x, y, o)
    const c = coherence(x, y, o)
    const f = toFlat(c.frequencies)
    const cross = { re: toFlat(real(pxy.values)), im: toFlat(imag(pxy.values)) }
    const coh = toFlat(c.values)
    const truth = data.truth(f)
    const trueMag = truth.cross.re.map((re, i) => db(Math.hypot(re, truth.cross.im[i] ?? 0)))
    const truePhase = truth.cross.re.map((re, i) => Math.atan2(truth.cross.im[i] ?? 0, re))
    // Break the wrapped true phase where it jumps by 2π.
    const tp = truePhase.map((v, i) => (i > 0 && Math.abs(v - (truePhase[i - 1] ?? v)) > Math.PI ? Number.NaN : v))
    // Display only: H has a zero at Nyquist, so clip magnitudes 60 dB below the true peak.
    const floor = Math.max(...trueMag.filter(Number.isFinite)) - 60
    const clip = (v: number) => Math.max(v, floor)
    return {
      f,
      pxx: toFlat(welch(x, o).values).map(db),
      pyy: toFlat(welch(y, o).values).map(db),
      mag: cross.re.map((re, i) => clip(db(Math.hypot(re, cross.im[i] ?? 0)))),
      phase: cross.re.map((re, i) => Math.atan2(cross.im[i] ?? 0, re)),
      coh,
      segments: Math.max(1, Math.floor((n - noverlap) / (L - noverlap))),
      delay: crossSpectralDelay(f, cross, coh, 0.5),
      truePxx: truth.sxx.map(db),
      truePyy: truth.syy.map(db),
      trueMag: trueMag.map(clip),
      truePhase: tp,
      trueCoh: truth.coherence,
      err: coh.reduce((a, v, i) => a + Math.abs(v - (truth.coherence[i] ?? 0)), 0) / f.length,
    }
  }, [data, nperseg, overlap, n])
  // Overlapping segments are correlated: count them as about half as many independent ones at 50%.
  const kEff = overlap === 50 ? Math.max(2, est.segments / 1.9) : est.segments
  const threshold = coherenceThreshold(kEff)
  const magRange = useHeldRange(
    padRange(extentOf([...est.mag, ...est.trueMag].filter(Number.isFinite)) ?? [-40, 20], 0.05),
    `${radius}-${gain}`,
  )
  const psdRange = useHeldRange(
    padRange(
      extentOf([...est.pxx, ...est.pyy, ...est.truePxx, ...est.truePyy].filter(Number.isFinite)) ?? [-40, 20],
      0.05,
    ),
    `${radius}-${gain}-${noise}`,
  )
  const buildCoherence = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          ...(values.threshold
            ? [referenceLines({ y: [{ value: threshold, label: 'null 95%' }] }, { colour: tk.muted, dash: 'dashed' })]
            : []),
          lines([
            { name: 'estimated coherence', x: est.f, y: est.coh, colour: tk.tab0 },
            ...(values.truth ? [{ name: 'true coherence', x: est.f, y: est.trueCoh, colour: tk.fg }] : []),
          ]),
        ],
        { figure: fig, x: X_AXIS, y: { label: 'magnitude-squared coherence', limits: [0, 1.02] } },
      ),
    [est, threshold, values.threshold, values.truth, tk],
  )
  const buildPhase = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          ...(values.truth
            ? [lines([{ name: 'true phase −2πf(delay + 1)', x: est.f, y: est.truePhase, colour: tk.fg }])]
            : []),
          points([{ name: 'estimated phase', x: est.f, y: est.phase, colour: tk.tab0, size: 3 }]),
        ],
        { figure: fig, x: X_AXIS, y: { label: 'phase of S_xy (rad)', limits: [-Math.PI, Math.PI] } },
      ),
    [est, values.truth, tk],
  )
  const buildMagnitude = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'estimated |S_xy|', x: est.f, y: est.mag, colour: tk.tab0 },
            ...(values.truth ? [{ name: 'true |S_xy|', x: est.f, y: est.trueMag, colour: tk.fg }] : []),
          ]),
        ],
        { figure: fig, x: X_AXIS, y: { label: '|S_xy| (dB)', limits: magRange } },
      ),
    [est, magRange, values.truth, tk],
  )
  const buildPsd = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'S_xx estimate', x: est.f, y: est.pxx, colour: tk.tab1 },
            { name: 'S_yy estimate', x: est.f, y: est.pyy, colour: tk.tab2 },
            ...(values.truth
              ? [
                  { name: 'true S_xx', x: est.f, y: est.truePxx, colour: tk.fg, dash: 'dashed' as const },
                  { name: 'true S_yy', x: est.f, y: est.truePyy, colour: tk.fg },
                ]
              : []),
          ]),
        ],
        { figure: fig, x: X_AXIS, y: { label: 'PSD (dB)', limits: psdRange } },
      ),
    [est, psdRange, values.truth, tk],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Coherence between two signals"
      purpose="The cross-spectrum's phase is the coupling filter's phase (a straight line whose slope is the delay), and the coherence is the share of y's power at each frequency that x explains linearly; both need averaging over segments, and one segment gives coherence 1 everywhere."
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · input x (AR(2))" columns={3}>
            <NumberField
              label="pole radius"
              value={radius}
              onChange={(v) => set({ radius: v })}
              min={0}
              max={0.98}
              step={0.01}
            />
            <NumberField
              label="pole frequency"
              value={frequency}
              onChange={(v) => set({ frequency: v })}
              min={0.02}
              max={0.45}
              step={0.005}
            />
            <Choice label="samples n" value={n} options={SAMPLES} onChange={(v) => set({ n: v })} />
          </ControlPanel>
          <ControlPanel title="2 · y = gain · lowpass(x delayed) + v" columns={3}>
            <NumberField
              label="delay (samples)"
              value={delay}
              onChange={(v) => set({ delay: v })}
              min={0}
              max={30}
              step={1}
              integer
            />
            <NumberField label="gain" value={gain} onChange={(v) => set({ gain: v })} min={0} max={3} step={0.05} />
            <NumberField
              label="noise sd of v"
              value={noise}
              onChange={(v) => set({ noise: v })}
              min={0}
              max={5}
              step={0.05}
            />
          </ControlPanel>
          <ControlPanel title="3 · Welch averaging" columns={2}>
            <Choice label="segment length L" value={nperseg} options={SEGMENTS} onChange={(v) => set({ nperseg: v })} />
            <Choice label="overlap %" value={overlap} options={OVERLAPS} onChange={(v) => set({ overlap: v })} />
          </ControlPanel>
          <ControlPanel title="4 · reveal" columns={2}>
            <Toggle label="true values" value={values.truth} onChange={(v) => set({ truth: v })} />
            <Toggle label="95% null threshold" value={values.threshold} onChange={(v) => set({ threshold: v })} />
          </ControlPanel>
        </div>
      }
      readouts={[
        { label: 'segments K', value: est.segments },
        { label: '95% null threshold', value: threshold.toFixed(3) },
        { label: 'mean |Ĉ − C|', value: est.err.toFixed(3) },
        {
          label: 'delay from the phase slope',
          value: Number.isFinite(est.delay.delay)
            ? `${est.delay.delay.toFixed(2)} samples (${est.delay.bins} bins)`
            : '—',
        },
        { label: 'true group delay', value: `${delay + 1} samples` },
      ]}
      caption="omai-engine's csd, coherence and welch on a coupled pair whose truth gives S_xy = H S_xx and C = |H|²S_xx/(|H|²S_xx + S_vv) exactly (ink); magnitudes are clipped 60 dB below the true peak, since the filter's zero at Nyquist sends |S_xy| to −∞. The filter is gain·[¼, ½, ¼] after the delay, so the true group delay is delay + 1 samples; the delay readout is a coherence-weighted line through the unwrapped phase. Shorten the segments: estimates settle but blur the peak; lengthen them: the coherence estimate is biased up towards 1 and noisy, because fewer segments are averaged. The dashed level is the coherence two independent signals exceed 5% of the time with this many segments (50% overlap counted as about K/1.9 independent ones)."
    >
      <div className="grid gap-2 md:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          group="coherence"
          aspect={720 / 300}
          narrowAspect={1.4}
          build={buildCoherence}
        />
        <ResponsiveChart
          className="min-w-0"
          group="coherence"
          aspect={720 / 300}
          narrowAspect={1.4}
          build={buildPhase}
        />
        <ResponsiveChart
          className="min-w-0"
          group="coherence"
          aspect={720 / 300}
          narrowAspect={1.4}
          build={buildMagnitude}
        />
        <ResponsiveChart className="min-w-0" group="coherence" aspect={720 / 300} narrowAspect={1.4} build={buildPsd} />
      </div>
    </FigureFrame>
  )
}
