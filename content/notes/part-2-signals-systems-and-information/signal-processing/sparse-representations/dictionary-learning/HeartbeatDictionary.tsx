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
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { ksvdAlgorithm, modAlgorithm, sparseEncode } from 'omai-engine/optim'
import { keyFromPath } from 'omai-engine/random'
import { fromStorage, type Tensor, toArray, transpose } from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'
import { overlapAdd, RECORDED_RATE, recordedTrace, syntheticTrace, useRecording, windows } from '../_shared/heartbeat'

const N = 1500
const STRIDE = 8
/** The learnt atoms are drawn in this many rows, their columns this many samples apart. */
const ATOM_ROWS = 4
const ATOM_GAP = 6
/** The heights of the trace and of each bottom plot. */
const TOP = 360
const BOTTOM = 150
/** The stretch of the trace drawn at the top. */
const SHOWN = 600

/** The dictionary times the codes, L × n. */
function rebuild(D: number[][], X: number[][]): number[][] {
  return D.map((row) => X[0].map((_, c) => row.reduce((acc, d, j) => acc + d * X[j][c], 0)))
}

type Source = 'synthetic' | 'recorded'
type Update = 'ksvd' | 'mod'
const SOURCES: { value: Source; label: string }[] = [
  { value: 'synthetic', label: 'synthetic beats' },
  { value: 'recorded', label: 'recorded ECG (MIT-BIH record 208)' },
]
const UPDATES: { value: Update; label: string }[] = [
  { value: 'ksvd', label: 'K-SVD' },
  { value: 'mod', label: 'method of optimal directions' },
]
const LENGTHS = [24, 32, 48, 64].map((value) => ({ value, label: String(value) }))
const SHOWN_T = Array.from({ length: SHOWN }, (_, t) => t)

/** A learnt run: the windows, the windows as omai rows, the dictionary and objective per round, and the atoms by use. */
type Learnt = {
  win: ReturnType<typeof windows>
  rows: Tensor
  states: { D: number[][]; objective: number }[]
  order: number[]
  use: number[]
}

/** The rounds of K-SVD or MOD on the windows of x, a round per slice so the page stays responsive. */
function* learn(x: number[], L: number, k: number, s: number, update: Update, rounds: number, seed: number) {
  const win = windows(x, L, STRIDE)
  // omai takes the windows and the atoms as rows; the initial atoms are k windows drawn with the seed's key.
  const rows = transpose(win.Y) as Tensor
  const options = { key: keyFromPath(0, `dictionary-learning/heartbeat/train/${seed}`), tol: 1e-6 }
  const alg =
    update === 'ksvd' ? ksvdAlgorithm(rows, k, Math.min(s, k), options) : modAlgorithm(rows, k, Math.min(s, k), options)
  const states: Learnt['states'] = []
  let code: ArrayLike<number> = []
  for (const { state: st } of iterate(alg, { maxSteps: rounds })) {
    states.push({
      D: toArray(transpose(fromStorage(st.dictionary, [k, L], 'float64'))) as number[][],
      objective: st.error ** 2 / 2,
    })
    code = st.code
    yield states.length / (rounds + 1)
  }
  // Atoms in order of use at the end, most used first; both updates keep each atom's index across rounds.
  const n = win.starts.length
  const use = Array.from({ length: k }, (_, j) => {
    let count = 0
    for (let i = 0; i < n; i++) if (code[i * k + j] !== 0) count += 1
    return count
  })
  const order = Array.from({ length: k }, (_, j) => j).sort((a, b) => use[b] - use[a] || a - b)
  const learnt: Learnt = { win, rows, states, order, use }
  return learnt
}

/** The last finished result, kept while a newer job runs. */
function useLastResult<R>(result: R | undefined): R | undefined {
  const [held, setHeld] = useState<R | undefined>(undefined)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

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

export function HeartbeatDictionary() {
  const tk = useTokens()
  const { values, set } = useParams({
    source: 'synthetic' as Source,
    ectopic: 0.1,
    noise: 0.08,
    wander: 0.2,
    start: 170,
    L: 32,
    k: 24,
    s: 3,
    update: 'ksvd' as Update,
    rounds: 15,
    seed: 1,
    w: 120,
  })
  const { source, ectopic, noise, wander, start, L, k, s, update, rounds, seed, w } = values
  const recorded = source === 'recorded'
  const recording = useRecording(recorded)

  const data = useMemo(() => {
    if (recorded) return recording ? recordedTrace(recording, N, start * RECORDED_RATE) : null
    return syntheticTrace(N, seed, { ectopic, noise, wander })
  }, [recorded, recording, start, seed, ectopic, noise, wander])

  const stages = useMemo(
    () => [{ name: 'learning', run: () => (data ? learn(data.x, L, k, s, update, rounds, seed) : null) }],
    [data, L, k, s, update, rounds, seed],
  )
  const job = useJob<Learnt | null>({ stages, inputs: [data, L, k, s, update, rounds, seed] })
  const value = useLastResult(job.phase === 'done' ? (job.result ?? undefined) : undefined) ?? null
  const stale = job.phase === 'running'
  // The window length and atom count of the drawn run (the controls may be ahead while a job runs).
  const shownL = value?.win.Y.length ?? L
  const shownK = value?.use.length ?? k
  const shownS = Math.min(s, shownK)

  const key = `${source}|${start}|${ectopic}|${noise}|${wander}|${L}|${k}|${s}|${update}|${rounds}|${seed}`
  const states = value?.states ?? []
  const playback = usePlayback(Math.max(states.length, 1), { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [key, pause, seek])
  const step = states.length ? Math.min(playback.frame, states.length - 1) : 0

  const coded = useMemo(() => {
    // `states` is indexed, so it has to be checked rather than assumed. An
    // empty run would leave no round to read `.D` from, and reading it off
    // undefined takes the whole page down rather than the one figure.
    if (!value || !data || !value.states[step]) return null
    const D = value.states[step].D
    const codes = sparseEncode(value.rows, transpose(D), { algorithm: 'omp', nNonzeroCoefs: shownS })
    const X = toArray(transpose(codes)) as number[][]
    const rebuilt = overlapAdd(N, shownL, value.win.starts, value.win.means, rebuild(D, X))
    const rms = (ref: readonly number[]) =>
      Math.sqrt(rebuilt.reduce((acc, v, t) => acc + (Number.isFinite(v) ? (v - ref[t]) ** 2 : 0), 0) / N)
    return { D, X, trace: rebuilt, errNoisy: rms(data.x), errClean: data.clean ? rms(data.clean) : NaN }
  }, [value, data, step, shownS, shownL])

  // The window under the handle, snapped to a training window.
  const c = Math.min(Math.round(w / STRIDE), (value?.win.starts.length ?? 1) - 1)
  const chosen = useMemo(() => {
    if (!value || !coded || !data) return null
    const t0 = value.win.starts[c]
    const mean = value.win.means[c]
    const idx = Array.from({ length: shownL }, (_, i) => t0 + i)
    const used = coded.X.map((row, j) => ({ j, coef: row[c] })).filter((a) => a.coef !== 0)
    const parts = used.map((a) => ({ ...a, y: coded.D.map((row) => row[a.j] * a.coef + mean) }))
    const fit = idx.map((_, i) => mean + used.reduce((acc, a) => acc + coded.D[i][a.j] * a.coef, 0))
    return { t0, idx, y: idx.map((t) => data.x[t]), fit, parts, used: new Set(used.map((a) => a.j)) }
  }, [value, coded, c, shownL, data])

  // The atoms in a grid of ATOM_ROWS rows, each scaled to fit its cell, most used first down the columns.
  const atomRows = useMemo(() => {
    if (!value || !coded) return []
    return value.order.map((j, r) => {
      const col = coded.D.map((row) => row[j])
      const peak = Math.max(...col.map(Math.abs), 1e-12)
      const across = Math.floor(r / ATOM_ROWS) * (shownL + ATOM_GAP)
      return {
        j,
        x: col.map((_, i) => across + i),
        y: col.map((v) => -(r % ATOM_ROWS) + (0.42 * v) / peak),
        label: `atom ${r + 1}, used by ${value.use[j]} windows`,
      }
    })
  }, [value, coded, shownL])
  const atomColumns = Math.ceil(shownK / ATOM_ROWS)

  const current = states[step]
  const opacity = stale ? 0.4 : 1

  const traceRange = useMemo<Range>(
    () =>
      niceRange(
        padRange(
          extentOf(
            [...(data?.x.slice(0, SHOWN) ?? []), ...(coded?.trace.slice(0, SHOWN) ?? [])].filter(Number.isFinite),
          ) ?? [-1, 1],
          0.04,
        ),
      ),
    [data, coded],
  )
  const buildTrace = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'trace', x: SHOWN_T, y: data?.x.slice(0, SHOWN) ?? [], colour: tk.muted, width: 1 },
            {
              name: 'rebuild',
              x: SHOWN_T,
              y: coded?.trace.slice(0, SHOWN) ?? [],
              colour: tk.tab0,
              width: 1.5,
              opacity,
            },
          ]),
          ...(chosen
            ? [
                verticals([chosen.t0, chosen.t0 + shownL - 1], traceRange, tk.fg),
                points([
                  {
                    x: [chosen.t0],
                    y: [traceRange[1]],
                    labels: ['window'],
                    symbol: 'none',
                    labelOffset: [2, 8],
                    labelColour: tk.fg,
                  },
                ]),
              ]
            : []),
        ],
        {
          figure: fig,
          x: { label: 'sample $t$', limits: [0, SHOWN - 1] },
          y: { label: 'amplitude', limits: traceRange },
        },
      ),
    [data, coded, chosen, shownL, traceRange, opacity, tk],
  )
  const buildAtoms = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(
            atomRows.map((a): Curve => {
              const used = chosen?.used.has(a.j) ?? false
              return {
                name: a.label,
                x: a.x,
                y: a.y,
                colour: used ? tk.tab1 : tk.muted,
                width: used ? 2 : 1.25,
                opacity,
              }
            }),
          ),
        ],
        {
          figure: fig,
          legend: false,
          x: {
            label: 'learnt atoms, most used first (down each column)',
            format: () => '',
            limits: [-1, atomColumns * (shownL + ATOM_GAP) - ATOM_GAP],
          },
          y: { format: () => '', limits: [-ATOM_ROWS + 0.5, 0.5] },
        },
      ),
    [atomRows, chosen, atomColumns, shownL, opacity, tk],
  )
  const buildObjective = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'objective',
              x: states.map((_, t) => t),
              y: states.map((st) => st.objective),
              colour: tk.tab0,
              markers: true,
              opacity,
            },
          ]),
          ...(current
            ? [points([{ name: 'this round', x: [step], y: [current.objective], colour: tk.fg, size: 10 }])]
            : []),
        ],
        {
          figure: fig,
          legend: false,
          x: { label: 'round', limits: [0, Math.max(states.length - 1, 1)] },
          y: { label: '$\\frac{1}{2}\\|Y - DX\\|^2$', scale: 'log' },
        },
      ),
    [states, current, step, opacity, tk],
  )
  const buildWindow = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([{ name: 'window', x: chosen?.idx ?? [], y: chosen?.y ?? [], colour: tk.muted, size: 4 }]),
          lines([
            ...(chosen?.parts ?? []).map((p): Curve => ({
              name: `atom ${(value?.order.indexOf(p.j) ?? 0) + 1} × ${formatNumber(p.coef)}`,
              x: chosen?.idx ?? [],
              y: p.y,
              colour: tk.tab1,
              width: 1,
              opacity,
            })),
            {
              name: 'rebuild',
              x: chosen?.idx ?? [],
              y: chosen?.fit ?? [],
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
          x: { label: 'sample $t$', limits: [c * STRIDE, c * STRIDE + shownL - 1] },
          y: { label: 'amplitude' },
        },
      ),
    [chosen, value, c, shownL, opacity, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A dictionary learnt from a heartbeat"
      caption={`Top: ${SHOWN} samples of an electrocardiogram (grey) and its rebuild (blue): every window of ${L} samples, taken every ${STRIDE} samples less its mean, is coded with $s$ atoms by orthogonal matching pursuit, and the overlapping rebuilds are averaged. The synthetic trace has beats of 54 to 66 samples, a fraction of them ectopic (wide, with no P wave), plus baseline wander and noise. The recorded trace is lead MLII of MIT-BIH Arrhythmia Database record 208 (in mV), decimated from 360 Hz to 90 Hz so that a beat spans about 53 samples; about one beat in five is a premature ventricular beat. Drag the dashed window to choose one. Middle: the learnt atoms, each scaled to fit its cell, in order of use down each column; the atoms the chosen window uses are coloured. Bottom: the chosen window (grey dots), its rebuild (dashed) and the $s$ atoms that make it, each times its coefficient (orange). Right: the training objective by round. Play the rounds: the initial atoms are random windows, and the learnt ones become the QRS spike, the T wave, the P wave and the ectopic shape. Many atoms are the same spike at different shifts, because a window can start anywhere in a beat; convolutional sparse coding shares one atom across all shifts instead. Once the atoms are learnt, the rebuild keeps the beats and removes part of the noise: its RMS error against the clean trace falls below the noise level $\\sigma$, because white noise is not sparse in these atoms.`}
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
                ladder={[0, 0.1, 0.3]}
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
              max={280}
              ladder={[0, 60, 170, 270]}
            />
          )}
          <Choice label="window length $L$" value={L} onChange={(v) => set({ L: v })} options={LENGTHS} />
          <NumberField
            label="atoms $k$"
            value={k}
            onChange={(v) => set({ k: v })}
            min={2}
            max={40}
            integer
            ladder={[8, 16, 24, 32]}
          />
          <NumberField label="atoms per window $s$" value={s} onChange={(v) => set({ s: v })} min={1} max={6} integer />
          <Select
            width="auto"
            label="dictionary update"
            value={update}
            onChange={(v) => set({ update: v })}
            options={UPDATES}
          />
          <NumberField
            label="rounds"
            value={rounds}
            onChange={(v) => set({ rounds: v })}
            min={1}
            max={40}
            integer
            ladder={[5, 15, 30]}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={999} integer />
          <div className="w-full">
            <Player
              controller={playback}
              stamp={(t) => (t === 0 ? 'initial: random windows' : `round ${t} of ${states.length - 1}`)}
            />
          </div>
        </>
      }
      readouts={[
        { label: 'training objective', value: current ? formatNumber(current.objective) : '–' },
        { label: 'RMS difference from the noisy trace', value: coded ? formatNumber(coded.errNoisy) : '–' },
        ...(!recorded
          ? [{ label: 'RMS error against the clean trace', value: coded ? formatNumber(coded.errClean) : '–' }]
          : []),
        { label: 'training windows', value: value ? String(value.win.starts.length) : '–' },
      ]}
    >
      {!data || !value || !coded || !chosen ? (
        <p className="py-12 text-center text-sm text-muted-foreground">
          {data ? `Learning… ${Math.round(job.progress * 100)}%` : 'Loading the recording…'}
        </p>
      ) : (
        // A: the trace across the top; B: the atoms and D: the chosen window, two columns wide; C: the objective, two
        // rows tall on the right.
        <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
          <div className="md:col-span-3">
            <ResponsiveChart
              aspect={720 / TOP}
              narrowAspect={1.5}
              build={buildTrace}
              overlay={
                <DraggableLine
                  colour={tk.tab2}
                  axis="x"
                  value={w}
                  onChange={(v) => set({ w: v })}
                  min={0}
                  max={SHOWN - 96}
                  step={STRIDE}
                  label="window"
                />
              }
            />
          </div>
          <div className="min-w-0 md:col-span-2">
            <ResponsiveChart aspect={480 / BOTTOM} narrowAspect={2.4} build={buildAtoms} />
          </div>
          <div className="min-w-0 md:col-start-3 md:row-span-2 md:row-start-2">
            <ResponsiveChart aspect={230 / (2 * BOTTOM + 16)} narrowAspect={1.4} build={buildObjective} />
          </div>
          <div className="min-w-0 md:col-span-2">
            <ResponsiveChart aspect={480 / BOTTOM} narrowAspect={2.4} build={buildWindow} />
          </div>
        </div>
      )}
    </FigureFrame>
  )
}
