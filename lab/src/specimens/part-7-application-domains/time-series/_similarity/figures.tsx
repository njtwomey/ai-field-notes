/**
 * Time-series similarity: the matrix profile of a series with a planted motif and discord, computed anytime by
 * SCRIMP++ and played diagonal batch by batch, with a draggable subsequence's MASS distance profile; and dynamic time
 * warping with a Sakoe–Chiba band, its cost table filled row by row, the warping path and the lower bounds. The series
 * is omai-engine's `plantedSeries`; the profile `scrumpAlgorithm` (stepped by `iterate`) against `stump`, with
 * `motifs`, `discords` and `distanceProfile`; the warping `dtwAlgorithm`, `dtw`, `lbKeogh` and `lbKim`.
 */
import { useCallback, useEffect, useMemo } from 'react'
import { cartesian, heatmap, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  ControlPanel,
  DraggableLine,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  useParams,
  usePlayback,
  useTokens,
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { generate } from 'omai-engine/data'
import { plantedSeries } from 'omai-engine/datasets'
import { keyFromPath } from 'omai-engine/random'
import { distanceProfile, dtw, dtwAlgorithm, lbKeogh, lbKim } from 'omai-engine/signal'
import { toFlat } from 'omai-engine/tensor'
import { discords, motifs, scrumpAlgorithm, stump } from 'omai-engine/timeseries'
import { iterate } from 'omai-engine/trace'
import { slot } from '@lab/kit/plot/data'

const f3 = (v: number) => (Number.isFinite(v) ? formatNumber(Number(v.toPrecision(3))) : '—')
const range = (a: number, b: number) => Array.from({ length: b - a }, (_, i) => a + i)
/** At most this many SCRIMP++ states are kept for the player (the batch grows on long series). */
const MAX_FRAMES = 400

// ── Matrix profile ───────────────────────────────────────────────────────────────────────────────────────────────────

export function MatrixProfileFigure() {
  const t = useTokens()
  const { values, set } = useParams({
    n: 600,
    mRaw: 40,
    seed: 1,
    perStep: 12,
    prescrimp: true as boolean,
    probe: 85,
  })
  const { n, seed, perStep, prescrimp } = values
  const m = Math.max(8, Math.min(values.mRaw, Math.floor(n / 4)))
  const series = useMemo(
    () =>
      generate(plantedSeries, {
        knobs: { n, motifLength: m },
        key: keyFromPath(seed, 'lab/similarity/planted-series'),
      }),
    [n, m, seed],
  )
  const y = useMemo(() => Array.from(toFlat(series.data.values)), [series])
  const planted = series.truth.extra as { motifStarts: number[]; discordStart: number }
  const time = useMemo(() => range(0, n), [n])
  const L = n - m + 1
  const k = time.slice(0, L)

  // Every state of the run: the profile so far after each batch of diagonals (step 0: PreSCRIMP or nothing).
  const run = useMemo(() => {
    const diagonals = Math.max(1, L - Math.ceil(m / 4))
    const batch = Math.max(perStep, Math.ceil(diagonals / MAX_FRAMES))
    const frames: { done: number; profile: number[] }[] = []
    let total = 0
    for (const { state } of iterate(scrumpAlgorithm(y, m, { percentage: 1, batch, preScrump: prescrimp }), {
      seed: 7,
      maxSteps: MAX_FRAMES + 10,
    })) {
      total = state.order.length
      frames.push({
        done: state.done,
        profile: Array.from({ length: L }, (_, i) => state.profile.P[i * state.profile.k] ?? Number.NaN),
      })
    }
    return { frames, total, batch }
  }, [y, m, L, perStep, prescrimp])
  const exact = useMemo(() => {
    const mp = stump(y, m)
    return Array.from({ length: L }, (_, i) => mp.P[i * mp.k] ?? Number.NaN)
  }, [y, m, L])

  const pb = usePlayback(run.frames.length, { fps: 60 })
  const { pause, seek } = pb
  useEffect(() => {
    pause()
    seek(0)
  }, [run, pause, seek])
  const at = Math.min(pb.frame, run.frames.length - 1)
  const s = run.frames[at]
  const profile = useMemo(() => s.profile.map((v) => (Number.isFinite(v) ? v : Number.NaN)), [s])
  const shown = useMemo(() => profile.map((v) => (Number.isFinite(v) ? v : Number.POSITIVE_INFINITY)), [profile])
  const top = useMemo(() => {
    if (!shown.some(Number.isFinite)) return null
    const found = motifs(y, shown, { maxMotifs: 1, maxMatches: 2 })
    const idx = found.indices[0] ?? []
    return idx.length >= 2 && idx[1] >= 0 ? { a: idx[0], b: idx[1], distance: found.distances[0][1] } : null
  }, [y, shown])
  const odd = useMemo(() => {
    const d = discords(shown, m, 1)
    return d.indices.length > 0 ? { at: d.indices[0], distance: d.distances[0] } : null
  }, [shown, m])

  const p = Math.max(0, Math.min(L - 1, Math.round(values.probe)))
  const dp = useMemo(() => Array.from(distanceProfile(y, m, p)), [y, m, p])
  const best = dp.reduce((b, v, i) => (v < (dp[b] ?? Number.POSITIVE_INFINITY) ? i : b), p === 0 ? m : 0)
  const windowAt = useCallback(
    (start: number) => ({ x: time.slice(start, start + m), y: y.slice(start, start + m) }),
    [time, y, m],
  )
  const yMax = Math.sqrt(4 * m)

  const buildSeries = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'series', x: time, y, colour: t.muted, width: 1 },
            ...(top
              ? [
                  { name: 'motif', ...windowAt(top.a), colour: slot(t, 0), width: 2.5 },
                  { name: 'its match', ...windowAt(top.b), colour: slot(t, 1), width: 2.5 },
                ]
              : []),
            ...(odd ? [{ name: 'discord', ...windowAt(odd.at), colour: t.danger, width: 2.5 }] : []),
            { name: 'dragged window', ...windowAt(p), colour: t.fg, width: 1.5, dash: 'dashed' as const },
          ]),
        ],
        { figure: fig, x: { label: 'time', limits: [0, n] }, y: { label: 'value' } },
      ),
    [time, y, windowAt, top, odd, p, n, t],
  )
  const buildProfile = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'exact (STOMP)', x: k, y: exact, colour: t.fg, dash: 'dashed', width: 1 },
            { name: 'SCRIMP++ so far', x: k, y: profile, colour: slot(t, 2) },
          ]),
          ...(top
            ? [
                points([
                  { name: 'motif', x: [top.a, top.b], y: [top.distance, top.distance], colour: slot(t, 0), size: 8 },
                ]),
              ]
            : []),
          ...(odd ? [points([{ name: 'discord', x: [odd.at], y: [odd.distance], colour: t.danger, size: 8 }])] : []),
        ],
        { figure: fig, x: { label: 'time', limits: [0, n] }, y: { label: 'profile (NN dist.)', limits: [0, yMax] } },
      ),
    [k, exact, profile, top, odd, n, yMax, t],
  )
  const buildDistance = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'distance profile',
              x: k,
              y: dp.map((v) => (Number.isFinite(v) ? v : Number.NaN)),
              colour: slot(t, 3),
            },
            { name: 'window', x: [p, p], y: [0, yMax], colour: t.muted, dash: 'dashed', width: 1 },
          ]),
          points([{ name: 'best match', x: [best], y: [dp[best]], colour: t.fg, size: 8 }]),
        ],
        {
          figure: fig,
          x: { label: 'time', limits: [0, n] },
          y: { label: `distance to [${p}, ${p + m})`, limits: [0, yMax] },
        },
      ),
    [k, dp, p, best, n, m, yMax, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The matrix profile: motifs and discords"
      purpose="Every subsequence's distance to its nearest match: the lowest values are a repeated shape (a motif), the highest a shape seen nowhere else (a discord); SCRIMP++ has both long before it has finished."
      playback={pb}
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · series" columns={3}>
            <NumberField
              label="length"
              value={n}
              onChange={(v) => set({ n: v })}
              min={200}
              max={4000}
              step={50}
              integer
              ladder={[300, 600, 2000]}
            />
            <NumberField
              label="subsequence length m"
              value={values.mRaw}
              onChange={(v) => set({ mRaw: v })}
              min={8}
              max={300}
              step={1}
              integer
              ladder={[20, 40, 80]}
            />
            <NumberField
              label="seed"
              value={seed}
              onChange={(v) => set({ seed: v })}
              min={0}
              max={9999}
              step={1}
              integer
            />
          </ControlPanel>
          <ControlPanel title="2 · SCRIMP++" columns={2}>
            <NumberField
              label="diagonals per step"
              value={perStep}
              onChange={(v) => set({ perStep: v })}
              min={1}
              max={1000}
              step={1}
              integer
              ladder={[4, 12, 50]}
            />
            <Choice
              label="start"
              value={prescrimp}
              options={[
                { value: true, label: 'PreSCRIMP first' },
                { value: false, label: 'diagonals only' },
              ]}
              onChange={(v) => set({ prescrimp: v })}
            />
          </ControlPanel>
          <div className="w-full">
            <Player controller={pb} stamp={(i) => `${run.frames[i]?.done ?? 0} / ${run.total} diagonals`} />
          </div>
        </div>
      }
      readouts={[
        { label: 'diagonals done', value: `${s.done} of ${run.total}` },
        { label: 'top motif', value: top ? `${top.a} & ${top.b} (d = ${f3(top.distance)})` : '—' },
        { label: 'top discord', value: odd ? `${odd.at} (d = ${f3(odd.distance)})` : '—' },
        { label: 'planted', value: `motif at ${planted.motifStarts.join(' & ')}, discord at ${planted.discordStart}` },
        { label: 'dragged window', value: `[${p}, ${p + m}), best match ${best} (d = ${f3(dp[best])})` },
      ]}
      caption={`omai-engine plantedSeries (a slow wander with one shape planted twice, a flat segment with a spike once, and a noise change halfway), scrumpAlgorithm stepped by iterate, motifs, discords and distanceProfile (MASS), z-normalised, m = ${m}, exclusion zone ⌈m/4⌉. Top: the series with the current top motif pair (slots 1 and 2) and top discord (red); drag the vertical line to move the dashed window. Middle: the profile so far against the exact STOMP profile (dashed); step 0 is PreSCRIMP's approximation (or nothing), then each step evaluates ${run.batch} more diagonals in random order and the profile can only fall. Bottom: the distance profile of the dragged window; its minimum outside the exclusion zone is the window's matrix-profile value.`}
    >
      <div className="flex w-full flex-col gap-2">
        <ResponsiveChart
          aspect={720 / 260}
          build={buildSeries}
          overlay={
            <DraggableLine
              axis="x"
              value={p}
              onChange={(v) => set({ probe: v })}
              min={0}
              max={L - 1}
              step={1}
              label="window"
            />
          }
        />
        <ResponsiveChart aspect={720 / 190} build={buildProfile} />
        <ResponsiveChart aspect={720 / 190} build={buildDistance} />
      </div>
    </FigureFrame>
  )
}

// ── DTW ──────────────────────────────────────────────────────────────────────────────────────────────────────────────

type Cost = 'squared' | 'absolute'

/** The shape both series trace. */
const shape = (u: number) => Math.sin(2 * Math.PI * 1.5 * u) + 0.5 * Math.sin(2 * Math.PI * 4 * u)

/** The envelope of a series within a band of radius w: the running max and min over [i − w, i + w]. */
function envelope(y: readonly number[], w: number): { upper: number[]; lower: number[] } {
  const n = y.length
  const upper: number[] = []
  const lower: number[] = []
  for (let i = 0; i < n; i++) {
    const part = y.slice(Math.max(0, i - w), Math.min(n, i + w + 1))
    upper.push(Math.max(...part))
    lower.push(Math.min(...part))
  }
  return { upper, lower }
}

export function DtwFigure() {
  const t = useTokens()
  const { values, set } = useParams({ n: 50, warp: 1.6, window: 8, cost: 'squared' as Cost })
  const { n, warp, cost } = values
  const w = Math.min(values.window, n)
  // symmetric1 steps: D(i, j) = c(xᵢ, yⱼ) + min of its three predecessors; 'squared' reports √(Σ c²).
  const options = useMemo(
    () => ({
      window: w,
      stepPattern: 'symmetric1' as const,
      cost: cost === 'squared' ? ('squared' as const) : ('euclidean' as const),
    }),
    [w, cost],
  )
  // Two versions of one shape: y runs through it at a warped pace, t ↦ t^warp.
  const grid = useMemo(() => Array.from({ length: n }, (_, i) => (n === 1 ? 0 : i / (n - 1))), [n])
  const x = useMemo(() => grid.map(shape), [grid])
  const yv = useMemo(() => grid.map((u) => shape(u ** warp)), [grid, warp])
  const result = useMemo(() => dtw(x, yv, options), [x, yv, options])
  // The table after each row: dtwAlgorithm fills rows in place, so each frame keeps a copy.
  const frames = useMemo(
    () =>
      Array.from(iterate(dtwAlgorithm(x, yv, options), { maxSteps: n + 1 }), ({ state }) => Float64Array.from(state.g)),
    [x, yv, options, n],
  )
  const pb = usePlayback(frames.length, { fps: 60 })
  const { pause, seek } = pb
  useEffect(() => {
    pause()
    seek(0)
  }, [frames, pause, seek])
  const at = Math.min(pb.frame, frames.length - 1)
  const complete = at === frames.length - 1
  const g = frames[at]
  const z = useMemo(
    () =>
      range(0, n).map((i) =>
        range(0, n).map((j) => {
          const v = g[i * n + j] ?? Number.POSITIVE_INFINITY
          return Number.isFinite(v) ? Math.log10(1 + v) : Number.NaN
        }),
      ),
    [g, n],
  )
  // Hold the colour scale at the full table's range while it fills.
  const top = useMemo(() => {
    const last = Array.from(frames[frames.length - 1] ?? []).filter(Number.isFinite)
    return Math.log10(1 + Math.max(1e-9, ...last))
  }, [frames])
  const euclid = useMemo(() => dtw(x, yv, { ...options, window: 0 }).distance, [x, yv, options])
  const env = useMemo(() => envelope(yv, w), [yv, w])
  const idx = useMemo(() => range(0, n), [n])
  const band = useMemo(
    () => ({ lo: idx.map((i) => Math.max(0, i - w)), hi: idx.map((i) => Math.min(n - 1, i + w)) }),
    [idx, n, w],
  )
  const path = useMemo(() => result.index1.map((i, q) => [i, result.index2[q]] as const), [result])
  const links = useMemo(
    () => (complete ? path.filter((_, q) => q % Math.max(1, Math.round(path.length / 40)) === 0) : []),
    [complete, path],
  )

  const buildTable = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          heatmap(z, { x: idx, y: idx, smooth: 'cells', ramp: 'viridis', range: [0, top], label: 'log₁₀(1 + D)' }),
          lines([
            {
              name: 'band edges',
              x: [...band.lo, Number.NaN, ...band.hi],
              y: [...idx, Number.NaN, ...idx],
              colour: t.fg,
              dash: 'dashed',
              width: 1,
            },
            ...(complete
              ? [
                  {
                    name: 'warping path',
                    x: path.map((q) => q[1]),
                    y: path.map((q) => q[0]),
                    colour: slot(t, 0),
                    width: 2.5,
                  },
                ]
              : []),
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          legend: false,
          x: { label: 'j (index into y)', limits: [-0.5, n - 0.5] },
          y: { label: 'i (index into x)', limits: [-0.5, n - 0.5] },
        },
      ),
    [z, idx, top, band, complete, path, n, t],
  )
  const buildSeries = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'x', x: idx, y: x, colour: slot(t, 1) },
            { name: 'y', x: idx, y: yv.map((v) => v - 3), colour: slot(t, 2) },
            {
              name: 'envelope of y',
              x: [...idx, Number.NaN, ...idx],
              y: [...env.upper, Number.NaN, ...env.lower],
              colour: t.muted,
              dash: 'dashed',
              width: 1,
            },
            {
              name: 'matches',
              x: links.flatMap(([i, j]) => [i, j, Number.NaN]),
              y: links.flatMap(([i, j]) => [x[i], yv[j] - 3, Number.NaN]),
              colour: t.grid,
              width: 1,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'index', limits: [-0.5, n - 0.5] },
          y: { label: 'value (y shifted down by 3)', limits: [-5, 2] },
        },
      ),
    [idx, x, yv, env, links, n, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Dynamic time warping with a Sakoe–Chiba band"
      purpose="DTW aligns two versions of one shape run at different paces by the cheapest monotone path through their cost table; the band limits how far the path may stray from the diagonal, and the lower bounds sit below it without filling the table."
      playback={pb}
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · two series" columns={2}>
            <NumberField
              label="length"
              value={n}
              onChange={(v) => set({ n: v })}
              min={5}
              max={200}
              step={1}
              integer
              ladder={[30, 50, 100]}
            />
            <NumberField
              label="time warp (exponent)"
              value={warp}
              onChange={(v) => set({ warp: v })}
              min={0.3}
              max={3}
              step={0.1}
              ladder={[1, 1.6, 2.5]}
            />
          </ControlPanel>
          <ControlPanel title="2 · DTW" columns={2}>
            <NumberField
              label="band half-width w"
              value={values.window}
              onChange={(v) => set({ window: v })}
              min={0}
              max={200}
              step={1}
              integer
              ladder={[0, 4, 8, 50]}
            />
            <Choice
              label="local cost"
              value={cost}
              options={[
                { value: 'squared' as Cost, label: 'squared' },
                { value: 'absolute' as Cost, label: 'absolute' },
              ]}
              onChange={(v) => set({ cost: v })}
            />
          </ControlPanel>
          <div className="w-full">
            <Player controller={pb} stamp={(f) => `${f} of ${frames.length - 1} rows filled`} />
          </div>
        </div>
      }
      readouts={[
        { label: 'DTW distance', value: f3(result.distance) },
        { label: 'Euclidean (w = 0)', value: f3(euclid) },
        { label: 'LB_Keogh', value: f3(lbKeogh(x, yv, w)) },
        { label: 'LB_Kim', value: f3(lbKim(x, yv)) },
        { label: 'path length', value: path.length },
      ]}
      caption={`omai-engine dtwAlgorithm stepped by iterate (row i of the accumulated cost D(i, j) = c(xᵢ, yⱼ) + min of its three predecessors per step, symmetric1 steps), dtw, lbKeogh and lbKim; with the squared cost the distance is √D. Left: log₁₀(1 + D), empty outside the band |i − j| ≤ ${w} (its edges dashed), and the optimal warping path once the table is full. Right: x (top) and y (shifted down) with matched pairs joined, and y's band envelope that LB_Keogh measures x against (LB_Keogh is the Euclidean distance to the envelope, below DTW for either cost). A wider band never costs more; w = 0 is the Euclidean (or, with the absolute cost, the L1) distance. Play the table filling from row 0.`}
    >
      <div className="grid w-full gap-3 md:grid-cols-2">
        <ResponsiveChart aspect={1} build={buildTable} />
        <ResponsiveChart aspect={1} build={buildSeries} />
      </div>
    </FigureFrame>
  )
}
