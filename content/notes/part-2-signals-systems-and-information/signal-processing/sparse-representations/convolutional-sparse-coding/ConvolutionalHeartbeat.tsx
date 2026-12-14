import { useCallback, useEffect, useMemo, useState } from 'react'
import { cartesian, type Curve, lines, points } from 'omai-render/charts'
import { extentOf, type Figure, niceRange, padRange, type Range } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  useJob,
  usePlayback,
  useParams,
  useTokens,
  Choice,
} from 'omai-render/react'
import { formatNumber, type Tokens } from 'omai-render/theme'
import { RECORDED_RATE, recordedTrace, removeWander, syntheticTrace, useRecording } from '../_shared/heartbeat'
import { rowBaselines } from '../_shared/rows'
import { convolutionalDictionaryLearningAlgorithm, convolutionalSynthesis } from 'omai-engine/optim'
import { keyFromPath } from 'omai-engine/random'
import { toFlat } from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'

/** Samples in the trace: about fifteen beats. */
const N = 900
/** Width of the moving average subtracted to remove baseline wander. */
const DETREND = 121
/** Half-width of the zoom around the chosen time. */
const HALF = 45
/** FISTA steps per round of coding. */
const CODE_STEPS = 25
const FILTER_GAP = 8
const TOP = 300
const BOTTOM = 170

const detrend = (x: readonly number[]) => removeWander(x, DETREND)

type Source = 'synthetic' | 'recorded'
const SOURCES: { value: Source; label: string }[] = [
  { value: 'synthetic', label: 'synthetic beats' },
  { value: 'recorded', label: 'recorded ECG (MIT-BIH record 208)' },
]
const LENGTHS = [24, 32, 48, 64].map((value) => ({ value, label: String(value) }))
const TIME = Array.from({ length: N }, (_, n) => n)

/** One round of the learning: the filters (K × L), the maps (K × M), the objective and the count of non-zeros. */
type Round = { d: number[][]; z: number[][]; objective: number; nonzeros: number }

/** The palette slot of filter k. */
const slot = (tk: Tokens, k: number): string => [tk.tab0, tk.tab1, tk.tab2, tk.tab3, tk.tab4][k] ?? tk.fg

/** Vertical dashed lines at the given x values, across the y range. */
const verticals = (xs: readonly number[], y: Range, colour: string) =>
  lines([
    {
      x: xs.flatMap((x) => [x, x, x]),
      y: xs.flatMap(() => [y[0], y[1], Number.NaN]),
      colour,
      width: 1,
      dash: 'dashed',
    },
  ])

/** The rounds of convolutional dictionary learning, computed a round per slice so the page stays responsive. */
function* learn(y: number[], K: number, L: number, lambda: number, rounds: number, seed: number) {
  const alg = convolutionalDictionaryLearningAlgorithm(y, { filters: K, length: L, lambda, codeSteps: CODE_STEPS })
  const M = N - L + 1
  // The state holds the filters (K × L) and the maps (K × M) row-major.
  const rows = (flat: Float64Array, width: number) =>
    Array.from({ length: K }, (_, k) => Array.from(flat.subarray(k * width, (k + 1) * width)))
  const out: Round[] = []
  for (const { state: st } of iterate(alg, {
    key: keyFromPath(0, `convolutional-sparse-coding/${seed}`),
    maxSteps: rounds,
  })) {
    out.push({ d: rows(st.filters, L), z: rows(st.codes, M), objective: st.objective, nonzeros: st.nonzeros })
    yield out.length / (rounds + 1)
  }
  return out
}

const NONE: Round[] = []

/** The last finished result, kept while a newer job runs. */
function useLastResult<R>(result: R | undefined, initial: R): R {
  const [held, setHeld] = useState(initial)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

export function ConvolutionalHeartbeat() {
  const tk = useTokens()
  const { values, set } = useParams({
    source: 'synthetic' as Source,
    ectopic: 0.25,
    noise: 0.08,
    wander: 0.2,
    start: 170,
    K: 3,
    L: 48,
    lambda: 0.4,
    rounds: 10,
    seed: 1,
    t: 250,
  })
  const { source, ectopic, noise, wander, start, K, L, lambda, rounds, seed, t } = values
  const recorded = source === 'recorded'
  const recording = useRecording(recorded)

  const data = useMemo(() => {
    const ecg = recorded
      ? recording && recordedTrace(recording, N, start * RECORDED_RATE)
      : syntheticTrace(N, seed, { ectopic, noise, wander })
    if (!ecg) return null
    return { y: detrend(ecg.x), clean: ecg.clean && detrend(ecg.clean), beats: ecg.beats }
  }, [recorded, recording, start, seed, ectopic, noise, wander])

  const stages = useMemo(
    () => [{ name: 'learning', run: () => (data ? learn(data.y, K, L, lambda, rounds, seed) : NONE) }],
    [data, K, L, lambda, rounds, seed],
  )
  const job = useJob<Round[]>({ stages, inputs: [data, K, L, lambda, rounds, seed] })
  const states = useLastResult(job.phase === 'done' ? job.result : undefined, NONE)
  const stale = job.phase === 'running'

  const key = `${source}|${start}|${ectopic}|${noise}|${wander}|${K}|${L}|${lambda}|${rounds}|${seed}`
  const playback = usePlayback(Math.max(states.length, 1), { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [key, pause, seek])
  const step = states.length ? Math.min(playback.frame, states.length - 1) : 0
  const current: Round | undefined = states[step]
  // The filter count and length the drawn rounds were learnt with (the controls may be ahead while a job runs).
  const shownK = current?.d.length ?? K
  const shownL = current?.d[0]?.length ?? L

  const view = useMemo(() => {
    if (!current || !data) return null
    const { d, z } = current
    const rebuilt = toFlat(convolutionalSynthesis(d, z))
    // Each activation is drawn at its filter's peak, so it lines up with the wave it places.
    const peak = d.map((dk) => dk.reduce((best, v, l) => (Math.abs(v) > Math.abs(dk[best]) ? l : best), 0))
    const stems = z.map((zk, k) => {
      const top = Math.max(...zk.map(Math.abs), 1e-12)
      const x: number[] = []
      const y: number[] = []
      zk.forEach((v, m) => {
        if (v === 0) return
        x.push(m + peak[k], m + peak[k], m + peak[k])
        y.push(-k, -k + (0.8 * v) / top, Number.NaN)
      })
      return { x, y }
    })
    const filters = d.map((dk, k) => ({ x: dk.map((_, l) => k * (shownL + FILTER_GAP) + l), y: dk }))
    const rms = (ref: readonly number[]) => Math.sqrt(rebuilt.reduce((a, v, n) => a + (v - ref[n]) ** 2, 0) / N)
    return { rebuilt, stems, filters, rmsNoisy: rms(data.y), rmsClean: data.clean ? rms(data.clean) : NaN }
  }, [current, data, shownL])

  // The zoom: the copies of each filter placed within the window around t, each scaled by its activation.
  const zoom = useMemo(() => {
    if (!current || !data || !view) return null
    const lo = t - HALF
    const hi = t + HALF
    const copies = current.z.flatMap((zk, k) =>
      zk.flatMap((v, m) =>
        v === 0 || m + shownL - 1 < lo || m > hi
          ? []
          : [{ k, m, x: current.d[k].map((_, l) => m + l), y: current.d[k].map((dv) => v * dv) }],
      ),
    )
    const idx = Array.from({ length: hi - lo + 1 }, (_, i) => lo + i)
    return { lo, hi, idx, y: idx.map((n) => data.y[n]), fit: idx.map((n) => view.rebuilt[n]), copies }
  }, [current, data, view, t, shownL])

  const beats = data?.beats?.length ?? N / 60
  const opacity = stale ? 0.4 : 1

  const traceRange = useMemo<Range>(
    () => niceRange(padRange(extentOf([...(data?.y ?? []), ...(view?.rebuilt ?? [])]) ?? [-1, 1], 0.04)),
    [data, view],
  )
  const buildTrace = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'trace', x: TIME, y: data?.y ?? [], colour: tk.muted, width: 1 },
            { name: 'rebuild', x: TIME, y: view?.rebuilt ?? [], colour: tk.tab0, width: 1.5, opacity },
          ]),
          ...(zoom ? [verticals([zoom.lo, zoom.hi], traceRange, tk.fg)] : []),
        ],
        {
          figure: fig,
          x: { label: 'sample $n$', limits: [0, N - 1] },
          y: { label: 'amplitude (detrended)', limits: traceRange },
        },
      ),
    [data, view, zoom, traceRange, opacity, tk],
  )
  const buildMaps = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          ...rowBaselines(
            Array.from({ length: shownK }, (_, k) => -k),
            Array.from({ length: shownK }, (_, k) => `filter ${k + 1}`),
            [0, N - 1],
            tk.muted,
          ),
          lines(
            (view?.stems ?? []).map((s, k) => ({
              name: `filter ${k + 1}`,
              ...s,
              colour: slot(tk, k),
              width: 2,
              opacity,
            })),
          ),
          ...(zoom ? [verticals([zoom.lo, zoom.hi], [-shownK + 0.4, 1], tk.fg)] : []),
        ],
        {
          figure: fig,
          legend: false,
          x: { label: 'activation maps, one row per filter', limits: [0, N - 1] },
          y: { format: () => '', limits: [-shownK + 0.4, 1] },
        },
      ),
    [view, zoom, shownK, opacity, tk],
  )
  const buildFilters = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(
            (view?.filters ?? []).map((f, k) => ({
              name: `filter ${k + 1}`,
              ...f,
              colour: slot(tk, k),
              width: 2,
              opacity,
            })),
          ),
        ],
        {
          figure: fig,
          legend: false,
          x: {
            label: 'learnt filters',
            format: () => '',
            limits: [-2, shownK * (shownL + FILTER_GAP) - FILTER_GAP + 1],
          },
          y: { label: 'tap value' },
        },
      ),
    [view, shownK, shownL, opacity, tk],
  )
  const buildZoom = useCallback(
    (fig: Figure) => {
      const copies: Curve[] = (zoom?.copies ?? []).map((c) => ({
        name: `filter ${c.k + 1} at ${c.m}`,
        x: c.x,
        y: c.y,
        colour: slot(tk, c.k),
        width: 1.25,
        opacity,
      }))
      return cartesian(
        [
          points([{ name: 'trace', x: zoom?.idx ?? [], y: zoom?.y ?? [], colour: tk.muted, size: 3 }]),
          lines([
            ...copies,
            {
              name: 'rebuild',
              x: zoom?.idx ?? [],
              y: zoom?.fit ?? [],
              colour: tk.fg,
              width: 1.5,
              dash: 'dashed',
              opacity,
            },
          ]),
        ],
        {
          figure: fig,
          legend: false,
          x: { label: 'sample $n$', limits: [t - HALF, t + HALF] },
          y: { label: 'amplitude' },
        },
      )
    },
    [zoom, t, opacity, tk],
  )
  const buildObjective = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'objective',
              x: states.map((_, s) => s),
              y: states.map((s) => s.objective),
              colour: tk.tab0,
              markers: true,
              opacity,
            },
          ]),
          points([{ name: 'this round', x: [step], y: [current?.objective ?? NaN], colour: tk.fg, size: 10 }]),
        ],
        {
          figure: fig,
          legend: false,
          x: { label: 'round', limits: [0, Math.max(states.length - 1, 1)] },
          y: { label: 'objective' },
        },
      ),
    [states, step, current, opacity, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Convolutional sparse coding of a heartbeat"
      caption={`Top: ${N} samples of an electrocardiogram (synthetic beats, or lead MLII of MIT-BIH Arrhythmia Database record 208 decimated to 90 Hz, in which about one beat in five is a premature ventricular beat) with its baseline wander removed (grey; a moving average over ${DETREND} samples is subtracted) and its rebuild (blue), $\\sum_k z_k \\ast d_k$. Below it: the activation maps $z_k$, one row per filter in that filter's colour, each stem drawn at its filter's peak so it lines up with the wave it places. Bottom left: the $K$ learnt filters $d_k$, each of unit norm or less. Bottom middle: a zoom on the dashed window (drag it on the top chart): the trace (grey dots), the copies of each filter placed in the window, each scaled by its activation (coloured), and their sum (dashed). Bottom right: the objective $\\frac{1}{2}\\|y - \\sum_k z_k \\ast d_k\\|^2 + \\lambda \\sum_k \\|z_k\\|_1$ by round; each round codes by ${CODE_STEPS} FISTA steps, warm-started, then refits the filters by least squares. Play the rounds: the initial filters are random stretches of the trace; the learnt ones become the normal beat, a QRS complex followed by its T wave (often as two variants that share the normal beats), and the wide ectopic beat, which fires only at the ectopic beats. One filter serves every position, so each beat costs about one activation where a dictionary of windows needs several atoms per window. Lower $\\lambda$ for more, smaller activations that fit finer detail and some of the noise.`}
      playback={playback}
      controls={
        <>
          <Choice label="data" value={source} onChange={(v) => set({ source: v })} options={SOURCES} />
          {!recorded && (
            <>
              <NumberField
                label="ectopic beats (fraction)"
                value={ectopic}
                onChange={(v) => set({ ectopic: v })}
                min={0}
                max={0.5}
                ladder={[0, 0.1, 0.25, 0.4]}
              />
              <NumberField
                label="noise $\sigma$"
                value={noise}
                onChange={(v) => set({ noise: v })}
                min={0}
                max={0.3}
                ladder={[0, 0.03, 0.08, 0.15]}
              />
              <NumberField
                label="baseline wander"
                value={wander}
                onChange={(v) => set({ wander: v })}
                min={0}
                max={1}
                ladder={[0, 0.2, 0.5]}
              />
            </>
          )}
          {recorded && (
            <NumberField
              label="start of the stretch (s)"
              value={start}
              onChange={(v) => set({ start: v })}
              min={0}
              max={290}
              ladder={[0, 60, 170, 270]}
            />
          )}
          <NumberField label="filters $K$" value={K} onChange={(v) => set({ K: v })} min={1} max={5} integer />
          <Choice label="filter length $L$" value={L} onChange={(v) => set({ L: v })} options={LENGTHS} />
          <NumberField
            label="penalty $\lambda$"
            value={lambda}
            onChange={(v) => set({ lambda: v })}
            min={0.02}
            max={2}
            log
            ladder={[0.1, 0.2, 0.4, 0.8]}
          />
          <NumberField
            label="rounds"
            value={rounds}
            onChange={(v) => set({ rounds: v })}
            min={1}
            max={30}
            integer
            ladder={[5, 10, 20]}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={999} integer />
          <div className="w-full">
            <Player
              controller={playback}
              stamp={(s) => (s === 0 ? 'initial: random stretches' : `round ${s} of ${states.length - 1}`)}
            />
          </div>
        </>
      }
      readouts={[
        { label: 'objective', value: current ? formatNumber(current.objective) : '–' },
        { label: 'non-zeros', value: current ? String(current.nonzeros) : '–' },
        { label: 'non-zeros per beat', value: current ? formatNumber(current.nonzeros / beats) : '–' },
        ...(!recorded
          ? [{ label: 'RMS error against the clean trace', value: view ? formatNumber(view.rmsClean) : '–' }]
          : []),
        { label: 'RMS difference from the trace', value: view ? formatNumber(view.rmsNoisy) : '–' },
      ]}
    >
      {!data || !current || !view || !zoom ? (
        <p className="py-12 text-center text-sm text-muted-foreground">
          {data ? `Learning… ${Math.round(job.progress * 100)}%` : 'Loading the recording…'}
        </p>
      ) : (
        <div className="flex flex-col gap-3">
          <ResponsiveChart
            aspect={720 / TOP}
            narrowAspect={1.6}
            build={buildTrace}
            overlay={
              <DraggableLine
                colour={tk.tab5}
                axis="x"
                value={t}
                onChange={(v) => set({ t: v })}
                min={HALF}
                max={N - 1 - HALF}
                step={1}
                label="zoom centre"
              />
            }
          />
          <ResponsiveChart
            aspect={720 / (40 + 36 * shownK)}
            narrowAspect={400 / (40 + 36 * shownK)}
            build={buildMaps}
          />
          <div className="grid grid-cols-1 gap-3 md:grid-cols-3">
            <ResponsiveChart aspect={230 / BOTTOM} build={buildFilters} />
            <ResponsiveChart aspect={230 / BOTTOM} build={buildZoom} />
            <ResponsiveChart aspect={230 / BOTTOM} build={buildObjective} />
          </div>
        </div>
      )}
    </FigureFrame>
  )
}
