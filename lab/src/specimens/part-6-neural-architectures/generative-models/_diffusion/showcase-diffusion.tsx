/**
 * Diffusion on a seven-component Gaussian mixture with its exact noised score (`mixture.ts`, composed from
 * omai-engine's autodiff, ODE solvers and diffusion samplers): forward noising under the VP SDE, and DDPM, DDIM and the
 * probability-flow ODE carrying the same noise back to the data.
 */
import { useCallback, useEffect, useMemo } from 'react'
import { cartesian, heatmap, lines, points, vectorField, type Layer } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  ControlPanel,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  Toggle,
  useParams,
  usePlayback,
  useTokens,
} from 'omai-render/react'
import { item, mean, tensor, toFlat } from 'omai-engine/tensor'
import { normal, keyFromPath } from 'omai-engine/random'
import { formatValue } from '@lab/views'
import {
  discreteSamplerRun,
  logDensity,
  probabilityFlowRun,
  sampleMixture,
  SCHEDULE,
  score,
  sharedStart,
  type AnisotropicMixture,
  type SamplerRun,
} from './mixture'

type Tok = ReturnType<typeof useTokens>
const f3 = (v: number) => (Number.isFinite(v) ? formatValue(Number(v.toPrecision(3))) : '—')
const linspace = (lo: number, hi: number, n: number) =>
  Array.from({ length: n }, (_, i) => lo + ((hi - lo) * i) / (n - 1))

// Six components on a ring with unequal weights and one elongated blob in the middle.
const RING = Array.from(
  { length: 6 },
  (_, k) => [2.4 * Math.cos((k * Math.PI) / 3), 2.4 * Math.sin((k * Math.PI) / 3)] as [number, number],
)
const MIX: AnisotropicMixture = {
  weights: [0.2, 0.1, 0.2, 0.1, 0.2, 0.1, 0.1],
  means: [...RING, [0, 0]],
  stds: [...RING.map((): [number, number] => [0.22, 0.22]), [0.7, 0.18]],
}
const BOX: [number, number] = [-4, 4]
const GX = linspace(BOX[0], BOX[1], 64)
const GRID = tensor(GX.flatMap((y) => GX.map((x) => [x, y])))
const AX = linspace(-3.5, 3.5, 11)
const ARROWS_AT = tensor(AX.flatMap((y) => AX.map((x) => [x, y])))
/** Arrow grid spacing: the longest arrow at each t is drawn 0.8 of it. */
const ARROW_SPACING = AX[1] - AX[0]
const FLOOR = -8
// The continuous VP SDE of Song et al. (β from 0.1 to 20); its discrete DDPM schedule has T steps, step k at t = k/T.
const T = 200

/** log p_t on the grid, floored, as heatmap rows (row 0 at the bottom). */
function densityAt(t: number) {
  const v = toFlat(logDensity(MIX, GRID, t))
  return GX.map((_, i) => Array.from(v.slice(i * GX.length, (i + 1) * GX.length), (z) => Math.max(FLOOR, z)))
}

/**
 * Score arrows at time t: ∇log p_t rescaled so that the longest arrow is 0.8 of the grid spacing. The score's size
 * changes by orders of magnitude over t (it grows as 1/σ(t) near the data), so a fixed scale shows only arrowheads at
 * one end of the player or overlapping shafts at the other; `largest` is the largest |σ(t)·∇log p_t|.
 */
function scoreArrows(t: number) {
  const s = Math.max(SCHEDULE.sigma(t), 1e-3)
  const g = toFlat(score(MIX, ARROWS_AT, t))
  const p = toFlat(ARROWS_AT)
  let largest = 0
  for (let i = 0; i < g.length / 2; i++) largest = Math.max(largest, Math.hypot(g[2 * i], g[2 * i + 1]))
  const k = largest > 0 ? (0.8 * ARROW_SPACING) / largest : 0
  return {
    largest: s * largest,
    vectors: Array.from({ length: p.length / 2 }, (_, i) => ({
      from: [p[2 * i], p[2 * i + 1]] as [number, number],
      to: [p[2 * i] + k * g[2 * i], p[2 * i + 1] + k * g[2 * i + 1]] as [number, number],
      magnitude: 1,
    })),
  }
}

/** The background log p_t layer, shared by every panel. */
const densityLayer = (z: number[][], opacity: number, colourBar: boolean): Layer =>
  heatmap(z, { x: GX, y: GX, ramp: 'blues', range: [FLOOR, 1.5], opacity, label: 'log p_t', colourBar })

// ── Forward noising ────────────────────────────────────────────────────────────────────────────────────────────────

const X0 = sampleMixture(MIX, 400, 'lab-showcase-diffusion-data')
// The same ε at every t, so each particle moves smoothly along x_t = α(t)·x₀ + σ(t)·ε.
const EPS = toFlat(normal(keyFromPath(0, 'lab-showcase-diffusion-eps'), [400, 2]))
const FORWARD_FRAMES = 60
// Frames are spaced as t = (k/K)², so the player spends its frames where the modes are still apart.
const timeOf = (k: number, frames: number) => (k / frames) ** 2

export function DiffusionForward() {
  const t0 = useTokens()
  const { values, set } = useParams({ arrows: true as boolean })
  const playback = usePlayback(FORWARD_FRAMES + 1, { fps: 30 })
  const k = Math.min(playback.frame, FORWARD_FRAMES)
  const t = timeOf(k, FORWARD_FRAMES)
  const a = SCHEDULE.alpha(t)
  const s = SCHEDULE.sigma(t)
  const z = useMemo(() => densityAt(Math.max(t, 1e-3)), [t])
  const xt = useMemo(() => {
    const x: number[] = []
    const y: number[] = []
    for (let i = 0; i < X0.length / 2; i++) {
      x.push(a * X0[2 * i] + s * EPS[2 * i])
      y.push(a * X0[2 * i + 1] + s * EPS[2 * i + 1])
    }
    return { x, y }
  }, [a, s])
  const field = useMemo(() => scoreArrows(Math.max(t, 1e-3)), [t])
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          densityLayer(z, 0.75, true),
          points([{ name: 'particles x_t', ...xt, colour: t0.tab1, size: 3 }]),
          ...(values.arrows ? [vectorField(field.vectors, { colour: t0.fg, head: 5, width: 1 })] : []),
        ],
        {
          figure: fig,
          aspect: 'equal',
          legend: false,
          x: { label: 'x₁', limits: BOX },
          y: { label: 'x₂', limits: BOX },
        },
      ),
    [z, xt, field, values.arrows, t0],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Forward noising of a mixture, with its exact score"
      purpose="The forward process shrinks the data towards 0 and adds Gaussian noise, so p_t blurs from seven sharp components into one standard normal; the score ∇log p_t points back towards where the data was."
      playback={playback}
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · reveal" columns={2}>
            <Toggle label="score field ∇log p_t" value={values.arrows} onChange={(v) => set({ arrows: v })} />
          </ControlPanel>
          <Player controller={playback} stamp={(p) => `t = ${f3(timeOf(p, FORWARD_FRAMES))}`} />
        </div>
      }
      readouts={[
        { label: 't', value: f3(t) },
        { label: 'mean scale α(t)', value: f3(a) },
        { label: 'noise sd σ(t)', value: f3(s) },
        { label: 'SNR α²/σ²', value: t === 0 ? '∞' : f3((a * a) / (s * s)) },
        { label: 'largest |σ(t)·∇log p_t| on the grid', value: t === 0 ? '—' : f3(field.largest) },
      ]}
      caption="The data are a seven-component Gaussian mixture (six on a ring, one elongated in the middle); x_t = α(t)·x₀ + σ(t)·ε under the variance-preserving SDE of omai-engine/stochastic (vpSde, β from 0.1 to 20), with one ε per particle held fixed over t. The background is log p_t (floored at −8), exact because a noised mixture is a mixture. Arrows are the score ∇log p_t (by omai autodiff of the log density), rescaled at each t so that the longest is 0.8 of the grid spacing: the score grows as 1/σ(t) near t = 0, so a fixed scale cannot show it over the whole player. σ(t)·∇log p_t = −ε̂ is the exact noise prediction, negated; the readout gives its largest size on the grid. The player's frames are spaced as t = (k/K)²: the ring's modes have merged by t ≈ 0.2, and p_t is close to N(0, I) by t ≈ 0.6."
    >
      <div className="mx-auto w-full max-w-xl">
        <ResponsiveChart aspect={1.1} build={build} />
      </div>
    </FigureFrame>
  )
}

// ── Reverse sampling: DDPM, DDIM and the probability-flow ODE ────────────────────────────────────────────────────────

const PARTICLES = 120
/** Paths are drawn for the first few particles only, so that DDPM's noisy paths stay readable. */
const PATHS = 25
const START = sharedStart(PARTICLES, 'lab-showcase-diffusion-prior')
const REVERSE_FRAMES = 80
const SAMPLERS = ['DDPM', 'DDIM', 'probability flow'] as const

/** The last state at or after the played time (times decrease along a run). */
function stateAt(run: SamplerRun, t: number) {
  let i = 0
  while (i + 1 < run.times.length && run.times[i + 1] >= t - 1e-9) i++
  return i
}

/** The mean data log density of a flat cloud. */
const meanLogDensity = (cloud: readonly number[]) =>
  item(
    mean(
      logDensity(MIX, tensor(Array.from({ length: cloud.length / 2 }, (_, i) => [cloud[2 * i], cloud[2 * i + 1]])), 0),
    ),
  )

function panelLayers(
  t: Tok,
  z: number[][],
  p: { now: { x: number[]; y: number[] }; path: { x: number[]; y: number[] } | null },
  vectors: ReturnType<typeof scoreArrows>['vectors'],
): Layer[] {
  return [
    densityLayer(z, 0.6, false),
    ...(p.path ? [lines([{ name: 'paths', ...p.path, colour: t.tab2, width: 0.8, opacity: 0.7 }])] : []),
    points([{ name: 'particles', ...p.now, colour: t.tab1, size: 4 }]),
    ...(vectors.length > 0 ? [vectorField(vectors, { colour: t.fg, head: 5, width: 1 })] : []),
  ]
}

export function DiffusionReverse() {
  const tk = useTokens()
  const { values, set } = useParams({ ddimSteps: 20, odeSteps: 30, paths: true as boolean, arrows: false as boolean })
  const { ddimSteps, odeSteps, paths, arrows } = values
  const playback = usePlayback(REVERSE_FRAMES + 1, { fps: 30 })
  const { pause, seek } = playback
  // Open at t = 1 (frame 0) whenever a sampler's steps change.
  useEffect(() => {
    pause()
    seek(0)
  }, [ddimSteps, odeSteps, pause, seek])
  const k = Math.min(playback.frame, REVERSE_FRAMES)
  const t = timeOf(REVERSE_FRAMES - k, REVERSE_FRAMES)

  // DDPM does not depend on the controls: run once per mount.
  const ddpm = useMemo(() => discreteSamplerRun(MIX, 'ddpm', START, T, 'lab-showcase-diffusion-reverse'), [])
  const ddim = useMemo(
    () => discreteSamplerRun(MIX, 'ddim', START, ddimSteps, 'lab-showcase-diffusion-reverse'),
    [ddimSteps],
  )
  const flow = useMemo(() => probabilityFlowRun(MIX, START, odeSteps), [odeSteps])
  const runs = useMemo(
    () =>
      ({ DDPM: ddpm, DDIM: ddim, 'probability flow': flow }) satisfies Record<(typeof SAMPLERS)[number], SamplerRun>,
    [ddpm, ddim, flow],
  )
  const z = useMemo(() => densityAt(Math.max(t, 1e-3)), [t])
  const vectors = useMemo(() => (arrows ? scoreArrows(Math.max(t, 1e-3)).vectors : []), [arrows, t])
  const panels = useMemo(
    () =>
      SAMPLERS.map((name) => {
        const run = runs[name]
        const i = stateAt(run, t)
        const cloud = run.clouds[i] ?? []
        const now = { x: cloud.filter((_, j) => j % 2 === 0), y: cloud.filter((_, j) => j % 2 === 1) }
        let path: { x: number[]; y: number[] } | null = null
        if (paths) {
          // The first particles' paths from x_T to their state now, separated by NaN breaks.
          const px: number[] = []
          const py: number[] = []
          const flats = run.clouds.slice(0, i + 1)
          for (let q = 0; q < PATHS; q++) {
            for (const f of flats) {
              px.push(f[2 * q] ?? Number.NaN)
              py.push(f[2 * q + 1] ?? Number.NaN)
            }
            px.push(Number.NaN)
            py.push(Number.NaN)
          }
          path = { x: px, y: py }
        }
        return { name, now, path, evaluations: run.evaluations[i] ?? 0 }
      }),
    [runs, t, paths],
  )
  // Sample quality: the average data log-density of each sampler's final particles, against true samples.
  const quality = useMemo(() => SAMPLERS.map((name) => meanLogDensity(runs[name].clouds.at(-1) ?? [])), [runs])
  const reference = useMemo(() => meanLogDensity(X0), [])
  const build = (j: number) => (fig: Figure) =>
    cartesian(panels[j] ? panelLayers(tk, z, panels[j], vectors) : [], {
      figure: fig,
      title: SAMPLERS[j],
      aspect: 'equal',
      legend: false,
      x: { label: 'x₁', limits: BOX },
      y: { label: 'x₂', limits: BOX },
    })
  // oxlint-disable-next-line react-hooks/exhaustive-deps -- each builder follows the panels, z and arrows
  const build0 = useCallback(build(0), [panels, z, vectors, tk])
  // oxlint-disable-next-line react-hooks/exhaustive-deps -- as above
  const build1 = useCallback(build(1), [panels, z, vectors, tk])
  // oxlint-disable-next-line react-hooks/exhaustive-deps -- as above
  const build2 = useCallback(build(2), [panels, z, vectors, tk])
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Reverse sampling: DDPM against DDIM against the probability-flow ODE"
      purpose="All three samplers start from the same noise and follow the same exact score back to the data; DDPM adds fresh noise every step and wanders, while DDIM and the probability-flow ODE are deterministic, travel smooth paths and need far fewer steps."
      playback={playback}
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · samplers" columns={2}>
            <NumberField
              label="DDIM steps"
              value={ddimSteps}
              onChange={(v) => set({ ddimSteps: v })}
              min={2}
              max={100}
              step={1}
              integer
            />
            <NumberField
              label="ODE steps (RK4)"
              value={odeSteps}
              onChange={(v) => set({ odeSteps: v })}
              min={2}
              max={100}
              step={1}
              integer
            />
          </ControlPanel>
          <ControlPanel title="2 · reveal" columns={2}>
            <Toggle label="paths" value={paths} onChange={(v) => set({ paths: v })} />
            <Toggle label="score field at t" value={arrows} onChange={(v) => set({ arrows: v })} />
          </ControlPanel>
          <Player controller={playback} stamp={(p) => `t = ${f3(timeOf(REVERSE_FRAMES - p, REVERSE_FRAMES))}`} />
        </div>
      }
      readouts={[
        ...panels.map((p, j) => ({
          label: p.name,
          value: `${p.evaluations} calls so far · final mean log p₀ ${f3(quality[j] ?? Number.NaN)}`,
        })),
        { label: 'true samples', value: `mean log p₀ ${f3(reference)}` },
      ]}
      caption={`${PARTICLES} particles drawn once from N(0, I) at t = 1 are carried to t ≈ 0 by each sampler, all driven by the mixture’s exact noise predictor (so no network is trained). DDPM: omai's ancestral sampler over all ${T} steps of the VP schedule; DDIM (η = 0, omai's ddimSampler) on an evenly spaced subsequence; the probability-flow ODE of the VP SDE (omai probabilityFlow) by RK4 (four score calls a step). Paths are drawn for 25 of the particles. The player's frames are spaced as t = (k/K)², denser near the data. Background: log p_t at the played time; arrows (revealed): ∇log p_t, rescaled as above. The readouts give the predictor calls so far and the average data log-density of the final particles, against that of true samples: DDIM and the ODE reach it with a small fraction of DDPM's calls. Lower the DDIM steps to 2–3 and its particles land between the modes.`}
    >
      <div className="grid grid-cols-1 gap-2 md:grid-cols-3">
        <ResponsiveChart aspect={1} build={build0} />
        <ResponsiveChart aspect={1} build={build1} />
        <ResponsiveChart aspect={1} build={build2} />
      </div>
    </FigureFrame>
  )
}
