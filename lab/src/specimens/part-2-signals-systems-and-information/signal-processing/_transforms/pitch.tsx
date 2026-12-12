/**
 * "Pitch and the cepstrum": a synthetic voiced sound with a known f₀ through formant resonators; its log spectrum,
 * liftered envelope, real cepstrum and YIN difference function; and pitch tracks against the true f₀ under vibrato.
 * The frame analyses are the page's compositions of omai-engine calls (`cepstralFrame`, `yinFrame`); the tracks are
 * omai-engine `audio.pyin` and `cepstralPitch` frame by frame.
 */
import { audio, cepstralPitch, getWindow } from 'omai-engine/signal'
import { mul, toFlat } from 'omai-engine/tensor'
import { cartesian, lines, points, referenceLines } from 'omai-render/charts'
import { extentOf, type Figure, padRange } from 'omai-render/figure'
import {
  ControlPanel,
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
} from 'omai-render/react'
import { useCallback, useMemo } from 'react'
import { useHeldRange } from '@lab/kit/plot/data'
import { cepstralFrame, voicedSound, yinFrame } from '../_shared/compute'
import { fmt, noise, range } from './common'

const FS = 8000
const FRAME = 1024

export function CepstrumPitchFigure() {
  const t = useTokens()
  const { values, set } = useParams({ f0: 140, f1: 730, f2: 1090, sigma: 0.02, lifter: 30, threshold: 0.1 })
  const { f0, f1, f2, sigma, lifter, threshold } = values
  const x = useMemo(() => {
    const v = voicedSound(FRAME, {
      fs: FS,
      f0,
      formants: [
        { frequency: f1, bandwidth: 90 },
        { frequency: f2, bandwidth: 110 },
        { frequency: 2440, bandwidth: 160 },
      ],
    }).x
    const w = noise('pitch', FRAME, sigma)
    return v.map((u, i) => u + (w[i] ?? 0))
  }, [f0, f1, f2, sigma])
  const cep = useMemo(() => cepstralFrame(x, { fs: FS, lifter, fmin: 60, fmax: 500 }), [x, lifter])
  const y = useMemo(() => yinFrame(x, { fs: FS, fmin: 60, fmax: 500, threshold }), [x, threshold])
  const period = 1000 / f0
  const levelRange = useHeldRange(padRange(extentOf([...cep.db, ...cep.envelopeDb]) ?? [-60, 40], 0.04))
  const buildSignal = useCallback(
    (fig: Figure) =>
      cartesian([lines([{ name: 'x', x: range(FRAME).map((i) => (1000 * i) / FS), y: x, colour: t.tab0 }])], {
        figure: fig,
        x: { label: 'time (ms)', limits: [0, (1000 * FRAME) / FS] },
        y: { label: 'x', limits: [-1.4, 1.4] },
      }),
    [x, t],
  )
  const buildSpectrum = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'log |X|', x: cep.f, y: cep.db, colour: t.muted },
            { name: 'liftered envelope', x: cep.f, y: cep.envelopeDb, colour: t.tab1 },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'frequency (Hz)', limits: [0, FS / 2] },
          y: { label: 'log |X| (dB)', limits: levelRange },
        },
      ),
    [cep, levelRange, t],
  )
  const buildCepstrum = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          referenceLines({ x: [{ value: period, label: 'true period' }] }, { colour: t.muted }),
          lines([{ name: 'real cepstrum', x: cep.q.map((q) => 1000 * q), y: cep.cepstrum, colour: t.tab0 }]),
          points([{ name: 'cepstral peak', x: [1000 * cep.quefrency], y: [cep.peak], colour: t.fg, size: 9 }]),
        ],
        {
          figure: fig,
          x: { label: 'quefrency / lag (ms)', limits: [0, 18] },
          y: { label: 'cepstrum', limits: [-0.3, 0.6] },
        },
      ),
    [cep, period, t],
  )
  const buildYin = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          referenceLines({ x: [{ value: period, label: 'true period' }] }, { colour: t.muted }),
          lines([{ name: 'd′(τ)', x: y.lags.map((l) => 1000 * l), y: y.dPrime, colour: t.tab2 }]),
          points([{ name: 'YIN dip', x: [1000 * y.period], y: [y.aperiodicity], colour: t.fg, size: 9 }]),
        ],
        {
          figure: fig,
          x: { label: 'quefrency / lag (ms)', limits: [0, 18] },
          y: { label: 'YIN d′(τ)', limits: [0, 1.6] },
        },
      ),
    [y, period, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Pitch from the cepstrum and from YIN"
      purpose="A voiced sound's spectrum is a comb of harmonics f₀ apart under a smooth formant envelope; the cepstrum separates the two, the envelope at low quefrency and the comb as a peak at one period, 1/f₀. YIN reads the period from where the signal best matches a delayed copy of itself."
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · voice" columns={4}>
            <NumberField
              label="true f₀ (Hz)"
              value={f0}
              onChange={(v) => set({ f0: v })}
              min={70}
              max={400}
              step={0.5}
            />
            <NumberField
              label="formant F₁ (Hz)"
              value={f1}
              onChange={(v) => set({ f1: v })}
              min={250}
              max={1000}
              step={10}
            />
            <NumberField
              label="formant F₂ (Hz)"
              value={f2}
              onChange={(v) => set({ f2: v })}
              min={800}
              max={2500}
              step={10}
            />
            <NumberField
              label="noise sd"
              value={sigma}
              onChange={(v) => set({ sigma: v })}
              min={0}
              max={0.3}
              step={0.005}
            />
          </ControlPanel>
          <ControlPanel title="2 · analysis">
            <NumberField
              label="lifter (samples)"
              value={lifter}
              onChange={(v) => set({ lifter: v })}
              min={10}
              max={60}
              step={1}
              integer
            />
          </ControlPanel>
        </div>
      }
      readouts={[
        { label: 'f₀ true (Hz)', value: fmt(f0, 1) },
        { label: 'f₀ cepstral peak (Hz)', value: fmt(cep.f0, 1) },
        { label: 'f₀ YIN (Hz)', value: `${fmt(y.f0, 1)}${y.voiced ? '' : ' (unvoiced)'}` },
        { label: 'error, cepstrum', value: `${fmt(100 * (cep.f0 / f0 - 1), 2)} %` },
        { label: 'error, YIN', value: `${fmt(100 * (y.f0 / f0 - 1), 2)} %` },
        { label: 'YIN aperiodicity d′(τ⋆)', value: fmt(y.aperiodicity, 3) },
      ]}
      caption="A 128 ms frame at 8 kHz of a synthetic voiced sound: glottal pulses at f₀ through three formant resonators (omai-engine lfilter), plus white noise. Top right: the Hann-windowed log spectrum and its liftered envelope (omai-engine realCepstrum and lifter; shorten the lifter to smooth it, lengthen it past one period and the harmonics leak back in). Bottom left: the real cepstrum, whose peak (omai-engine cepstralPitch, at a whole-sample quefrency) sits at the true period (dashed). Bottom right: YIN's cumulative-mean-normalised difference d′(τ); drag the threshold line: YIN takes the first dip below it. Raise f₀ above 300 Hz with a low threshold and the cepstral peak weakens first; with heavy noise both fall back to unvoiced or octave errors."
    >
      <div className="grid gap-2 lg:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={360 / 250} narrowAspect={1.3} build={buildSignal} />
        <ResponsiveChart className="min-w-0" aspect={360 / 250} narrowAspect={1.3} build={buildSpectrum} />
        <ResponsiveChart className="min-w-0" aspect={360 / 250} narrowAspect={1.3} build={buildCepstrum} />
        <ResponsiveChart
          className="min-w-0"
          aspect={360 / 250}
          narrowAspect={1.3}
          build={buildYin}
          overlay={
            <DraggableLine
              axis="y"
              value={threshold}
              onChange={(v) => set({ threshold: v })}
              min={0.02}
              max={0.5}
              step={0.01}
              label="threshold"
            />
          }
        />
      </div>
    </FigureFrame>
  )
}

export function PitchTrackFigure() {
  const t = useTokens()
  const { values, set } = useParams({ f0: 150, depth: 0.12, rate: 4, sigma: 0.05 })
  const { f0, depth, rate, sigma } = values
  const n = 2 * FS
  const sound = useMemo(() => voicedSound(n, { fs: FS, f0, vibrato: { depth, rate } }), [f0, depth, rate, n])
  const x = useMemo(() => {
    const w = noise('pitch-track', n, sigma)
    return sound.x.map((v, i) => v + (w[i] ?? 0))
  }, [sound, sigma, n])
  const truth = useMemo(() => {
    const idx = range(200).map((i) => Math.floor((i * n) / 200))
    return { t: idx.map((i) => i / FS), f: idx.map((i) => sound.f0[i] ?? Number.NaN) }
  }, [sound, n])
  const track = useMemo(() => {
    // pYIN on 50 ms frames with a 20 ms hop; a frame's time is its centre; unvoiced frames are NaN (gaps).
    const f = audio.pyin(x, { fmin: 60, fmax: 500, sr: FS, frameLength: 400, hopLength: 160, center: false }).f0
    return { t: Array.from(f, (_, i) => (i * 160 + 200) / FS), f: Array.from(f) }
  }, [x])
  const cepTrack = useMemo(() => {
    const L = 512
    const w = getWindow('hann', L, false)
    const tt: number[] = []
    const f: number[] = []
    for (let s = 0; s + L <= n; s += 160) {
      tt.push((s + L / 2) / FS)
      f.push(cepstralPitch(toFlat(mul(x.slice(s, s + L), w)), FS, { fmin: 60, fmax: 500 }))
    }
    return { t: tt, f }
  }, [x, n])
  const err = (tr: { t: number[]; f: number[] }) => {
    const e = tr.t
      .map((tt, i) => Math.abs((tr.f[i] ?? Number.NaN) / (sound.f0[Math.min(n - 1, Math.round(tt * FS))] ?? 1) - 1))
      .filter(Number.isFinite)
    return e.length ? (100 * e.reduce((a, b) => a + b, 0)) / e.length : Number.NaN
  }
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'true f₀', x: truth.t, y: truth.f, colour: t.fg }]),
          points([
            { name: 'pYIN', x: track.t, y: track.f, colour: t.tab0, size: 5 },
            { name: 'cepstral peak', x: cepTrack.t, y: cepTrack.f, colour: t.tab1, size: 5, symbol: 'triangle' },
          ]),
        ],
        { figure: fig, x: { label: 'time (s)', limits: [0, 2] }, y: { label: 'f₀ (Hz)', limits: [40, 450] } },
      ),
    [truth, track, cepTrack, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Pitch tracks under vibrato"
      purpose="Frame by frame, probabilistic YIN follows a moving f₀ to a fraction of a percent while the cepstral peak, read from longer frames at whole-sample quefrencies, is coarser and more prone to octave jumps."
      controls={
        <>
          <NumberField label="mean f₀ (Hz)" value={f0} onChange={(v) => set({ f0: v })} min={80} max={300} step={1} />
          <NumberField
            label="vibrato depth (fraction of f₀)"
            value={depth}
            onChange={(v) => set({ depth: v })}
            min={0}
            max={0.3}
            step={0.01}
          />
          <NumberField
            label="vibrato rate (Hz)"
            value={rate}
            onChange={(v) => set({ rate: v })}
            min={1}
            max={8}
            step={0.1}
          />
          <NumberField
            label="noise sd"
            value={sigma}
            onChange={(v) => set({ sigma: v })}
            min={0}
            max={0.3}
            step={0.005}
          />
        </>
      }
      readouts={[
        { label: 'mean |error|, pYIN', value: `${fmt(err(track), 2)} %` },
        { label: 'mean |error|, cepstrum', value: `${fmt(err(cepTrack), 2)} %` },
      ]}
      caption="Two seconds of a synthetic voiced sound with sinusoidal vibrato, at 8 kHz. Probabilistic YIN (omai-engine audio.pyin, 50 ms frames, 20 ms hop) and the cepstral peak (cepstralPitch on Hann-windowed 64 ms frames) against the true f₀ (ink). Raise the noise: pYIN marks frames unvoiced (gaps) before it errs; the cepstrum jumps to octaves."
    >
      <ResponsiveChart aspect={720 / 300} narrowAspect={1.3} build={build} />
    </FigureFrame>
  )
}
