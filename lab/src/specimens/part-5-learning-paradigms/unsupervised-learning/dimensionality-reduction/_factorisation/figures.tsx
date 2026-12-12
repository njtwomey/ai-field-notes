/**
 * Matrix factorisations: FastICA unmixing a cocktail party, NMF finding the strokes glyphs are made of, and factor
 * analysis against probabilistic PCA on data whose noise differs by feature, all from omai-engine
 * (`omai-engine/decomposition`). The data come from ./synthetic (engine draws); the page only aligns recovered
 * components with the true ones for display.
 */
import { useCallback, useEffect, useMemo, useState } from 'react'
import {
  factorAnalysis,
  fastIca,
  initialNmfFactors,
  nmfAlgorithm,
  pca,
  probabilisticPca,
} from 'omai-engine/decomposition'
import type { NmfLoss, NmfSolver } from 'omai-engine/decomposition'
import { keyFromPath } from 'omai-engine/random'
import { pearson, zscore } from 'omai-engine/stats'
import { toFlat } from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'
import { cartesian, heatmap, histogram, lines, points, referenceLines, type Layer } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  ControlPanel,
  FigureFrame,
  NumberField,
  Player,
  Readouts,
  ResponsiveChart,
  Select,
  usePlayback,
  useParams,
  useTokens,
  type PlaybackController,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { slot, useHeldRange } from '@lab/kit/plot/data'
import { cocktailParty, latentFactorModel, latentFactors, strokeGlyphs } from './synthetic'

const fmt = (v: number, digits = 3) => (Number.isFinite(v) ? formatNumber(Number(v.toPrecision(digits))) : '—')

/** Column c of a row-major matrix [n, d]. */
const column = (v: ArrayLike<number>, n: number, d: number, c: number) =>
  Array.from({ length: n }, (_, i) => v[i * d + c])

const standardise = (a: number[]) => Array.from(toFlat(zscore(a)))

const correlation = (a: number[], b: number[]) => pearson(a, b).statistic

/** The least and greatest finite values, padded by 5% (a flat run gets ± 1). */
function fitRange(values: readonly number[]): [number, number] {
  const finite = values.filter(Number.isFinite)
  if (finite.length === 0) return [0, 1]
  const lo = Math.min(...finite)
  const hi = Math.max(...finite)
  const pad = hi > lo ? 0.05 * (hi - lo) : 1
  return [lo - pad, hi + pad]
}

/** The value once it has stopped changing for `ms` (aifn's compute-on-release). */
function useSettled<T>(value: T, ms = 250): T {
  const [settled, setSettled] = useState(value)
  useEffect(() => {
    const id = setTimeout(() => setSettled(value), ms)
    return () => clearTimeout(id)
  }, [value, ms])
  return settled
}

/** A player over a run of `count` steps that opens on the last step and goes there again whenever `key` changes. */
function useRunPlayback(count: number, key: string): PlaybackController {
  const pb = usePlayback(count, { fps: 60 })
  const { pause, seek } = pb
  useEffect(() => {
    pause()
    seek(Math.max(0, count - 1))
  }, [key, count, pause, seek])
  return pb
}

/** Match each estimated component to the true source it correlates with most, signed and standardised for display. */
function align(estimates: number[][], truth: number[][]) {
  const used = new Set<number>()
  const out: { source: number; y: number[]; r: number }[] = []
  const order = estimates.map((e, k) => ({ k, best: Math.max(...truth.map((t) => Math.abs(correlation(e, t)))) }))
  order.sort((a, b) => b.best - a.best)
  for (const { k } of order) {
    let best = -1
    let r = 0
    truth.forEach((t, j) => {
      if (used.has(j)) return
      const c = correlation(estimates[k], t)
      if (best < 0 || Math.abs(c) > Math.abs(r)) {
        best = j
        r = c
      }
    })
    used.add(best)
    out.push({ source: best, y: standardise(estimates[k]).map((u) => (r < 0 ? -u : u)), r: Math.abs(r) })
  }
  return out.sort((a, b) => a.source - b.source)
}

const SOURCE_NAMES = ['sine', 'square wave', 'sawtooth']

/** Readouts under a small heading. */
function ReadoutGroup(props: { title: string; items: readonly { label: string; value: string }[] }) {
  return (
    <div className="flex flex-col gap-1">
      <div className="text-xs font-medium text-muted-foreground">{props.title}</div>
      <Readouts items={props.items} />
    </div>
  )
}

// ── 1 · Cocktail party ───────────────────────────────────────────────────────────────────────────────────────────────

export function CocktailPartySpecimen() {
  const t = useTokens()
  const { values: v, set } = useParams({ n: 400, noise: 0, seed: 0, iterations: 30 })
  const { n, noise, seed, iterations } = v
  const runKey = `${n}-${noise}-${seed}-${iterations}`
  const settledKey = useSettled(runKey)
  const stale = settledKey !== runKey
  const run = useMemo(() => {
    const [sn, snoise, sseed, sits] = settledKey.split('-').map(Number)
    const party = cocktailParty(sseed, { n: sn, noise: snoise })
    const x = { x: party.mixed }
    const truth = [0, 1, 2].map((c) => party.sources.map((s) => s[c]))
    // One FastICA session of `iterations` fixed-point steps (tol 0, so it never stops early), read at every step: the
    // same initial unmixing matrix throughout.
    const ica = fastIca
      .with({ nComponents: 3, tol: 0, maxIter: sits })
      .session(x, { key: keyFromPath(0, 'lab/ica', sseed), mode: 'eager', steps: sits })
    const steps = Array.from({ length: sits + 1 }, (_, k) => {
      const s = toFlat(ica.fittedAt(k).transform(party.mixed))
      return {
        aligned: align(
          [0, 1, 2].map((c) => column(s, sn, 3, c)),
          truth,
        ),
        change: ica.stateAt(k).change,
      }
    })
    const p = toFlat(pca.with({ nComponents: 3 }).fit(x).transform(party.mixed))
    const principal = align(
      [0, 1, 2].map((c) => column(p, sn, 3, c)),
      truth,
    )
    return {
      t: party.t,
      mixed: [0, 1, 2].map((c) => party.mixed.map((r) => r[c])),
      truth: truth.map(standardise),
      steps,
      principal,
    }
  }, [settledKey])
  const walk = useRunPlayback(run.steps.length, settledKey)
  const at = Math.min(walk.frame, run.steps.length - 1)
  const now = run.steps[at]
  const micRange = useHeldRange(fitRange(run.mixed.flat()), `${n}-${noise}-${seed}`)
  const fade = stale ? 0.45 : 1

  const buildMics = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(
            run.mixed.map((m, k) => ({
              name: `microphone ${k + 1}`,
              x: run.t,
              y: m,
              colour: slot(t, k + 3),
              width: 1.5,
              opacity: fade,
            })),
          ),
        ],
        {
          figure: fig,
          title: 'microphones',
          x: { label: 'time t', limits: [0, 8] },
          y: { label: 'microphone', limits: micRange },
        },
      ),
    [run, micRange, t, fade],
  )
  const buildIca = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            // Hidden names for the truth: one legend entry per source (the caption says dashed is the truth).
            ...run.truth.map((s, k) => ({
              name: `__truth${k}`,
              x: run.t,
              y: s,
              colour: slot(t, k),
              dash: 'dashed' as const,
              width: 1,
            })),
            ...now.aligned.map((a) => ({
              name: SOURCE_NAMES[a.source],
              x: run.t,
              y: a.y,
              colour: slot(t, a.source),
              width: 1.5,
              opacity: fade,
            })),
          ]),
        ],
        {
          figure: fig,
          title: 'FastICA',
          x: { label: 'time t', limits: [0, 8] },
          y: { label: 'source (standardised)', limits: [-2.6, 2.6] },
        },
      ),
    [run, now, t, fade],
  )
  const buildPca = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(
            run.principal.map((a) => ({
              name: `PC near the ${SOURCE_NAMES[a.source]}`,
              x: run.t,
              y: a.y,
              colour: slot(t, a.source),
              width: 1.5,
              opacity: fade,
            })),
          ),
        ],
        {
          figure: fig,
          title: 'PCA',
          x: { label: 'time t', limits: [0, 8] },
          y: { label: 'principal component', limits: [-2.6, 2.6] },
        },
      ),
    [run, t, fade],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="FastICA separates three voices that PCA cannot"
      purpose="Mixtures of independent non-Gaussian sources are more Gaussian than the sources, so turning the whitened data until each output is as non-Gaussian as possible recovers the sources; PCA only decorrelates, which leaves any rotation of them."
      playback={walk}
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · mixing" columns={3}>
            <NumberField
              label="samples n"
              value={n}
              onChange={(x) => set({ n: x })}
              min={50}
              max={4000}
              step={1}
              integer
              ladder={[200, 400, 1000]}
            />
            <NumberField
              label="sensor noise sd"
              value={noise}
              onChange={(x) => set({ noise: x })}
              min={0}
              max={0.5}
              step={0.01}
            />
            <NumberField
              label="mixing seed"
              value={seed}
              onChange={(x) => set({ seed: x })}
              min={0}
              max={20}
              step={1}
              integer
            />
          </ControlPanel>
          <ControlPanel title="2 · FastICA">
            <NumberField
              label="iterations"
              value={iterations}
              onChange={(x) => set({ iterations: x })}
              min={1}
              max={500}
              step={1}
              integer
              ladder={[10, 30, 100]}
            />
          </ControlPanel>
          <ControlPanel title="3 · iterations">
            <Player controller={walk} stamp={(k) => `iteration ${k}`} />
          </ControlPanel>
        </div>
      }
      caption="Data: three sources (a sine, a square wave and a sawtooth), each mixed into three microphones by a random 3 × 3 matrix drawn from the seed, plus sensor noise. Top: what the microphones hear. Middle: FastICA's sources at the chosen iteration (solid) over the true ones (dashed, same colour); play to watch the unmixing matrix turn from its random start. Bottom: the principal components, which are uncorrelated but still mixtures. Each estimate is matched to the source it correlates with most and shown standardised and signed, since ICA recovers sources only up to order, sign and scale."
    >
      <div className="flex flex-col gap-2">
        <ResponsiveChart aspect={720 / 200} narrowAspect={1.6} build={buildMics} />
        <ResponsiveChart aspect={720 / 200} narrowAspect={1.6} build={buildIca} />
        <ResponsiveChart aspect={720 / 200} narrowAspect={1.6} build={buildPca} />
        <div className="flex flex-wrap gap-x-8 gap-y-2">
          <ReadoutGroup
            title={`FastICA after ${at} iteration${at === 1 ? '' : 's'}`}
            items={[
              ...now.aligned.map((a) => ({ label: `|corr| with the ${SOURCE_NAMES[a.source]}`, value: fmt(a.r) })),
              { label: 'max | |⟨wᵢ, wᵢ′⟩| − 1 |', value: fmt(now.change, 2) },
            ]}
          />
          <ReadoutGroup
            title="PCA"
            items={run.principal.map((a) => ({ label: `|corr| with the ${SOURCE_NAMES[a.source]}`, value: fmt(a.r) }))}
          />
        </div>
      </div>
    </FigureFrame>
  )
}

// ── 2 · NMF on glyphs ────────────────────────────────────────────────────────────────────────────────────────────────

const SOLVERS: { value: 'mu-f' | 'mu-kl' | 'hals'; label: string; solver: NmfSolver; loss: NmfLoss }[] = [
  { value: 'mu-f', label: 'multiplicative, squared error', solver: 'mu', loss: 'frobenius' },
  { value: 'mu-kl', label: 'multiplicative, KL divergence', solver: 'mu', loss: 'kullback-leibler' },
  { value: 'hals', label: 'HALS, squared error', solver: 'hals', loss: 'frobenius' },
]
type SolverKey = (typeof SOLVERS)[number]['value']
const SOLVER_OPTIONS = SOLVERS.map(({ value, label }) => ({ value, label }))

const SIZE = 7
/** Panels per row of images, and the distance between their left edges (one blank column between them). */
const PANELS = 8
const PITCH = SIZE + 1

/** A size × size image from a flat row, top row first, as heatmap rows (row 0 at the bottom of the plot). */
const image = (v: ArrayLike<number>, offset: number, size: number) =>
  Array.from({ length: size }, (_, r) => Array.from({ length: size }, (_, c) => v[offset + (size - 1 - r) * size + c]))

/** One row of up to eight small images side by side, as one grid with blank (NaN) columns between, titled above. */
function imageRow(
  images: number[][][],
  titles: (string | undefined)[],
  colours: { ramp: 'blues' | 'rdbu'; range: [number, number]; centre?: number },
  ink: string,
  opacity: number,
): Layer[] {
  const width = PANELS * PITCH - 1
  const z = Array.from({ length: SIZE }, (_, r) =>
    Array.from({ length: width }, (_, c) => {
      const k = Math.floor(c / PITCH)
      const col = c % PITCH
      return col < SIZE && k < images.length ? images[k][r][col] : Number.NaN
    }),
  )
  const named = titles.flatMap((title, k) => (title === undefined ? [] : [{ title, x: k * PITCH }]))
  return [
    heatmap(z, { x: [0, width - 1], y: [0, SIZE - 1], smooth: 'cells', colourBar: false, opacity, ...colours }),
    ...(named.length
      ? [
          points([
            {
              x: named.map((p) => p.x - 0.5),
              y: named.map(() => SIZE - 0.2),
              labels: named.map((p) => p.title),
              symbol: 'none',
              labelColour: ink,
              labelOffset: [0, -6],
            },
          ]),
        ]
      : []),
  ]
}

/** Whole decades around the positive values, for a log axis. */
function decades(values: readonly number[]): [number, number] {
  const positive = values.filter((x) => Number.isFinite(x) && x > 0)
  if (positive.length === 0) return [0.1, 1]
  const lo = Math.floor(Math.log10(Math.min(...positive)))
  const hi = Math.ceil(Math.log10(Math.max(...positive)))
  return [10 ** lo, 10 ** (hi === lo ? hi + 1 : hi)]
}

export function NmfGlyphsSpecimen() {
  const t = useTokens()
  const { values: v, set } = useParams({
    n: 200,
    p: 0.3,
    noise: 0.05,
    seed: 0,
    solver: 'mu-f' as SolverKey,
    rank: 8,
    sweeps: 200,
  })
  const runKey = JSON.stringify([v.n, v.p, v.noise, v.seed, v.solver, v.rank, v.sweeps])
  const settledKey = useSettled(runKey)
  const stale = settledKey !== runKey
  const run = useMemo(() => {
    const [n, p, noise, seed, solverKey, rank, sweeps] = JSON.parse(settledKey) as [
      number,
      number,
      number,
      number,
      SolverKey,
      number,
      number,
    ]
    const x = strokeGlyphs(seed, { n, p, noise, size: SIZE })
    const s = SOLVERS.find((o) => o.value === solverKey) ?? SOLVERS[0]
    const start = initialNmfFactors(
      x,
      { nComponents: rank, init: 'random', wInit: null, hInit: null },
      keyFromPath(0, 'lab/nmf', seed),
    )
    // Every sweep's state (tol 0: never stop early). omai's error is the Frobenius norm ‖X − WH‖ (or √(2 KL)), so
    // ½ error² is the objective: ½‖X − WH‖² or the KL divergence.
    const steps = Array.from(
      iterate(nmfAlgorithm(x, start.w, start.h, { solver: s.solver, loss: s.loss, tol: 0 }), { maxSteps: sweeps }),
      ({ t: k, state }) => ({ t: k, objective: 0.5 * state.error ** 2, H: Float64Array.from(state.h.flat()) }),
    )
    const P = pca.with({ nComponents: rank }).fit({ x }).params.components
    return { rank, sweeps, steps, examples: x.slice(0, 6).flat(), pca: Float64Array.from(P.flat()) }
  }, [settledKey])
  const walk = useRunPlayback(run.steps.length, settledKey)
  const now = run.steps[Math.min(walk.frame, run.steps.length - 1)]
  const shown = Math.min(run.rank, PANELS)
  const fade = stale ? 0.45 : 1

  const glyphRow = useMemo(
    () =>
      imageRow(
        Array.from({ length: 6 }, (_, k) => image(run.examples, k * SIZE * SIZE, SIZE)),
        Array.from({ length: PANELS }, (_, k) => (k < 6 ? `glyph ${k + 1}` : undefined)),
        { ramp: 'blues', range: [0, 1] },
        t.fgSecondary,
        1,
      ),
    [run, t],
  )
  const partRow = useMemo(() => {
    const partMax = Math.max(1e-9, ...now.H)
    const scaled = now.H.map((x) => x / partMax)
    return imageRow(
      Array.from({ length: shown }, (_, k) => image(scaled, k * SIZE * SIZE, SIZE)),
      Array.from({ length: PANELS }, (_, k) => (k < shown ? `part ${k + 1}` : undefined)),
      { ramp: 'blues', range: [0, 1] },
      t.fgSecondary,
      fade,
    )
  }, [now, shown, t, fade])
  const pcaRow = useMemo(() => {
    const pcaMax = Math.max(1e-9, ...Array.from(run.pca, Math.abs))
    return imageRow(
      Array.from({ length: shown }, (_, k) => image(run.pca, k * SIZE * SIZE, SIZE)),
      Array.from({ length: PANELS }, (_, k) => (k < shown ? `PC ${k + 1}` : undefined)),
      { ramp: 'rdbu', range: [-pcaMax, pcaMax], centre: 0 },
      t.fgSecondary,
      fade,
    )
  }, [run, shown, t, fade])

  const buildRow = useCallback(
    (layers: Layer[]) => (fig: Figure) =>
      cartesian(layers, {
        figure: fig,
        aspect: 'equal',
        legend: false,
        tooltip: false,
        x: { show: false, splitLine: false, limits: [-0.5, PANELS * PITCH - 1.5] },
        y: { show: false, splitLine: false, limits: [-0.5, SIZE + 0.9] },
      }),
    [],
  )
  const buildGlyphs = useMemo(() => buildRow(glyphRow), [buildRow, glyphRow])
  const buildParts = useMemo(() => buildRow(partRow), [buildRow, partRow])
  const buildPcs = useMemo(() => buildRow(pcaRow), [buildRow, pcaRow])

  const objectiveRange = useHeldRange(
    decades(run.steps.map((s) => s.objective)),
    `${v.n}-${v.p}-${v.noise}-${v.seed}-${v.solver}-${v.rank}`,
  )
  const buildObjective = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'objective',
              x: run.steps.map((s) => s.t),
              y: run.steps.map((s) => s.objective),
              colour: slot(t, 0),
              opacity: fade,
            },
          ]),
          points([{ name: 'now', x: [now.t], y: [now.objective], colour: t.fg, size: 9 }]),
        ],
        {
          figure: fig,
          legend: false,
          x: { label: 'sweep', limits: [0, Math.max(1, run.sweeps)] },
          y: { label: 'objective', scale: 'log', limits: objectiveRange },
        },
      ),
    [run, now, objectiveRange, t, fade],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="NMF learns the strokes; PCA learns signed blends"
      purpose="With W and H held non-negative, each glyph is a sum of parts with no cancellation, so the parts NMF finds are the strokes the glyphs were drawn from; PCA's components mix strokes with positive and negative weights."
      playback={walk}
      readouts={[{ label: `sweep ${now.t}: objective`, value: fmt(now.objective, 5) }]}
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · glyphs" columns={4}>
            <NumberField
              label="glyphs n"
              value={v.n}
              onChange={(x) => set({ n: x })}
              min={20}
              max={3000}
              step={1}
              integer
              ladder={[100, 200, 1000]}
            />
            <NumberField
              label="stroke probability"
              value={v.p}
              onChange={(x) => set({ p: x })}
              min={0.1}
              max={0.8}
              step={0.05}
            />
            <NumberField
              label="noise sd"
              value={v.noise}
              onChange={(x) => set({ noise: x })}
              min={0}
              max={0.3}
              step={0.01}
            />
            <NumberField
              label="seed"
              value={v.seed}
              onChange={(x) => set({ seed: x })}
              min={0}
              max={20}
              step={1}
              integer
            />
          </ControlPanel>
          <ControlPanel title="2 · factorisation" columns={3}>
            <Select label="solver" value={v.solver} options={SOLVER_OPTIONS} onChange={(x) => set({ solver: x })} />
            <NumberField
              label="rank k"
              value={v.rank}
              onChange={(x) => set({ rank: x })}
              min={1}
              max={16}
              step={1}
              integer
              ladder={[4, 6, 8, 12]}
            />
            <NumberField
              label="sweeps"
              value={v.sweeps}
              onChange={(x) => set({ sweeps: x })}
              min={1}
              max={3000}
              step={1}
              integer
              ladder={[50, 200, 1000]}
            />
          </ControlPanel>
          <ControlPanel title="3 · sweeps">
            <Player controller={walk} stamp={(k) => `sweep ${k}`} />
          </ControlPanel>
        </div>
      }
      caption={`Data: ${v.n} glyphs on a ${SIZE} × ${SIZE} grid, each the union of strokes (the middle bars, the four edges and the two diagonals) switched on with probability ${v.p}, plus noise clipped at 0 (engine draws from the seed). First row: six glyphs. Second row: the first ${shown} rows of H, the parts NMF has found at the chosen sweep (white is 0, each part scaled to its largest pixel); play from the random start to watch them sharpen into strokes. Third row: the first ${shown} principal axes (red positive, blue negative), which overlay strokes with opposite signs. Bottom: the objective, which never increases. HALS solves each part exactly in turn and usually gets lower in the same number of sweeps than the multiplicative updates. The run starts once the controls have settled.`}
    >
      <div className="flex flex-col gap-1">
        <ResponsiveChart aspect={(PANELS * PITCH) / (SIZE + 1.6)} build={buildGlyphs} />
        <ResponsiveChart aspect={(PANELS * PITCH) / (SIZE + 1.6)} build={buildParts} />
        <ResponsiveChart aspect={(PANELS * PITCH) / (SIZE + 1.6)} build={buildPcs} />
        <ResponsiveChart aspect={720 / 200} narrowAspect={1.6} build={buildObjective} />
      </div>
    </FigureFrame>
  )
}

// ── 3 · Factor analysis against probabilistic PCA ────────────────────────────────────────────────────────────────────

const D = 8
const FEATURES = Array.from({ length: D }, (_, i) => i + 1)
const BAR = 0.25
const FEATURE_AXIS = { label: 'feature', limits: [0.4, D + 0.6] as [number, number], ticks: { interval: 1 } }

/** Bars of width 0.25 at the features, shifted for group k of three. */
const featureBars = (k: number, ys: readonly number[], name: string, colour: string, opacity = 1) => {
  const xs = FEATURES.map((f) => f + (k - 1) * 0.27)
  return histogram(xs, { bins: xs.flatMap((x) => [x - BAR / 2, x + BAR / 2]), weights: ys, name, colour, opacity })
}

/** Σⱼ Wᵢⱼ² per feature, from loadings given one row per factor (components[j][i]). */
const communality = (components: readonly (readonly number[])[]) =>
  Array.from({ length: D }, (_, i) => components.reduce((s, w) => s + w[i] ** 2, 0))

export function FactorAnalysisSpecimen() {
  const t = useTokens()
  const { values: v, set } = useParams({ n: 400, spread: 2, seed: 0, iterations: 100 })
  const { n, spread, seed, iterations } = v
  const runKey = `${n}-${spread}-${seed}-${iterations}`
  const settledKey = useSettled(runKey)
  const stale = settledKey !== runKey
  const run = useMemo(() => {
    const [sn, sspread, sseed, sits] = settledKey.split('-').map(Number)
    const x = { x: latentFactors(sseed, { n: sn, d: D, latent: 2, spread: sspread }) }
    const truth = latentFactorModel({ d: D, latent: 2, spread: sspread })
    // One factor-analysis session of `iterations` maximum-likelihood steps (tol −∞: never stop early), read at every
    // step: the noise variances, the loadings and the mean log-likelihood of the model at that step.
    const fa = factorAnalysis
      .with({ nComponents: 2, tol: Number.NEGATIVE_INFINITY, maxIter: sits })
      .session(x, { mode: 'eager', steps: sits })
    const pp = probabilisticPca.with({ nComponents: 2 }).fit(x)
    return {
      iterations: sits,
      steps: Array.from({ length: sits + 1 }, (_, k) => {
        const m = fa.fittedAt(k)
        return { t: k, ll: m.score(x), noise: m.params.noiseVariance, communality: communality(m.params.components) }
      }),
      trueNoise: truth.noise,
      trueCommunality: communality([0, 1].map((j) => truth.loadings.map((row) => row[j]))),
      ppcaNoise: pp.params.noiseVariance[0],
      ppcaCommunality: communality(pp.params.components),
      ppcaLl: pp.score(x),
    }
  }, [settledKey])
  const walk = useRunPlayback(run.steps.length, settledKey)
  const now = run.steps[Math.min(walk.frame, run.steps.length - 1)]
  const fade = stale ? 0.45 : 1

  // Held over every iteration, so the first one fits too.
  const top = Math.max(...run.trueNoise, ...run.steps.flatMap((s) => s.noise), run.ppcaNoise) * 1.1
  const ctop =
    Math.max(...run.trueCommunality, ...run.ppcaCommunality, ...run.steps.flatMap((s) => s.communality)) * 1.1
  const llRange = useHeldRange(fitRange([...run.steps.map((s) => s.ll), run.ppcaLl]), `${spread}-${seed}-${n}`)

  const buildNoise = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          featureBars(0, run.trueNoise, 'true ψᵢ', t.fg),
          featureBars(1, now.noise, 'factor analysis', slot(t, 0), fade),
          featureBars(
            2,
            FEATURES.map(() => run.ppcaNoise),
            'PPCA σ²',
            slot(t, 1),
            fade,
          ),
        ],
        { figure: fig, x: FEATURE_AXIS, y: { label: 'noise variance ψᵢ', limits: [0, top] } },
      ),
    [run, now, top, t, fade],
  )
  const buildCommunality = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          featureBars(0, run.trueCommunality, 'true', t.fg),
          featureBars(1, now.communality, 'factor analysis', slot(t, 0), fade),
          featureBars(2, run.ppcaCommunality, 'PPCA', slot(t, 1), fade),
        ],
        { figure: fig, x: FEATURE_AXIS, y: { label: 'communality Σⱼ Wᵢⱼ²', limits: [0, ctop] } },
      ),
    [run, now, ctop, t, fade],
  )
  const buildLl = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'factor analysis (EM)',
              x: run.steps.map((s) => s.t),
              y: run.steps.map((s) => s.ll),
              colour: slot(t, 0),
              opacity: fade,
            },
          ]),
          referenceLines({ y: [{ value: run.ppcaLl, label: 'PPCA maximum' }] }, { colour: t.muted, dash: 'dashed' }),
          points([{ name: 'now', x: [now.t], y: [now.ll], colour: t.fg, size: 9 }]),
        ],
        {
          figure: fig,
          x: { label: 'EM iteration', limits: [0, Math.max(1, run.iterations)] },
          y: { label: 'log-likelihood per row', limits: llRange },
        },
      ),
    [run, now, llRange, t, fade],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Factor analysis models each feature's own noise; PPCA shares one"
      purpose="Both fit x = Wz + ε with two factors; factor analysis gives every feature its own noise variance, while probabilistic PCA forces one shared σ², so on features with large noise its loadings absorb noise as if it were signal."
      playback={walk}
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · data" columns={3}>
            <NumberField
              label="samples n"
              value={n}
              onChange={(x) => set({ n: x })}
              min={30}
              max={5000}
              step={1}
              integer
              ladder={[100, 400, 2000]}
            />
            <NumberField
              label="largest noise variance"
              value={spread}
              onChange={(x) => set({ spread: x })}
              min={0.05}
              max={4}
              step={0.05}
            />
            <NumberField
              label="seed"
              value={seed}
              onChange={(x) => set({ seed: x })}
              min={0}
              max={20}
              step={1}
              integer
            />
          </ControlPanel>
          <ControlPanel title="2 · EM">
            <NumberField
              label="EM iterations"
              value={iterations}
              onChange={(x) => set({ iterations: x })}
              min={1}
              max={2000}
              step={1}
              integer
              ladder={[30, 100, 500]}
            />
          </ControlPanel>
          <ControlPanel title="3 · EM">
            <Player controller={walk} stamp={(k) => `iteration ${k}`} />
          </ControlPanel>
        </div>
      }
      caption={`Data: ${n} draws of x = Wz + ε in ${D} features with two factors loading on blocks of features, and noise variances rising geometrically from 0.05 (feature 1) to ${spread} (feature ${D}) (engine draws from the seed). Top: the noise variance of each feature: the truth (ink), factor analysis at the chosen iteration (blue) and PPCA's single σ² (orange). Middle: each feature's communality, the variance the factors explain, which is the part of the loadings that does not depend on their rotation. Bottom: factor analysis's log-likelihood per iteration, which never decreases, against PPCA's closed-form maximum (dashed). Raise the largest noise variance to widen the gap.`}
    >
      <div className="flex flex-col gap-2">
        <ResponsiveChart aspect={720 / 200} narrowAspect={1.6} build={buildNoise} />
        <ResponsiveChart aspect={720 / 200} narrowAspect={1.6} build={buildCommunality} />
        <ResponsiveChart aspect={720 / 180} narrowAspect={1.6} build={buildLl} />
        <ReadoutGroup
          title={`EM iteration ${now.t}`}
          items={[
            { label: 'FA log-likelihood per row', value: fmt(now.ll, 5) },
            { label: 'PPCA (closed form)', value: fmt(run.ppcaLl, 5) },
            { label: 'PPCA shared σ²', value: fmt(run.ppcaNoise) },
          ]}
        />
      </div>
    </FigureFrame>
  )
}
