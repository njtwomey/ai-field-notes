import { useCallback, useMemo } from 'react'
import palette from '@design/palette.json'
import { cartesian, heatmap, lines, points, vectorField } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  Toggle,
  useParams,
  usePlayback,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { item, linspace, mean, tensor, toFlat } from 'omai-engine/tensor'
import {
  discreteSamplerRun,
  logDensity,
  probabilityFlowRun,
  score,
  sharedStart,
  type AnisotropicMixture,
  type SamplerRun,
} from '../_shared/anisotropic-mixture'

const f3 = (v: number) => (Number.isFinite(v) ? formatNumber(Number(v.toPrecision(3))) : '—')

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
const GX = toFlat(linspace(BOX[0], BOX[1], 64))
const GRID = tensor(GX.flatMap((y) => GX.map((x) => [x, y])))
const AX = toFlat(linspace(-3.5, 3.5, 11))
const ARROWS_AT = tensor(AX.flatMap((y) => AX.map((x) => [x, y])))
const ARROW_SPACING = (AX[1] ?? 0) - (AX[0] ?? 0)
const FLOOR = -8
const T = 200

function densityAt(t: number) {
  const v = toFlat(logDensity(MIX, GRID, t))
  return GX.map((_, i) => Array.from(v.slice(i * GX.length, (i + 1) * GX.length), (z) => Math.max(FLOOR, z)))
}

/** The score on a coarse grid, as arrows scaled so the longest spans 0.8 of the grid spacing. */
function scoreArrows(t: number) {
  const g = toFlat(score(MIX, ARROWS_AT, t))
  const p = toFlat(ARROWS_AT)
  let largest = 0
  for (let i = 0; i < g.length / 2; i++) largest = Math.max(largest, Math.hypot(g[2 * i] ?? 0, g[2 * i + 1] ?? 0))
  const k = largest > 0 ? (0.8 * ARROW_SPACING) / largest : 0
  return Array.from({ length: p.length / 2 }, (_, i) => ({
    from: [p[2 * i] ?? 0, p[2 * i + 1] ?? 0] as [number, number],
    to: [(p[2 * i] ?? 0) + k * (g[2 * i] ?? 0), (p[2 * i + 1] ?? 0) + k * (g[2 * i + 1] ?? 0)] as [number, number],
    magnitude: 1,
  }))
}

const timeOf = (k: number, frames: number) => (k / frames) ** 2
const PARTICLES = 120
const PATHS = 25
const START = sharedStart(PARTICLES, 'showcase-diffusion-prior')
const REVERSE_FRAMES = 80
const SAMPLERS = ['DDPM', 'DDIM', 'probability flow'] as const

/** The last state at or before the played time (times decrease along a run). */
function stateAt(run: SamplerRun, t: number) {
  let i = 0
  while (i + 1 < run.times.length && (run.times[i + 1] ?? 0) >= t - 1e-9) i++
  return i
}

const meanLogDensity = (cloud: readonly number[]) =>
  item(
    mean(
      logDensity(
        MIX,
        tensor(Array.from({ length: cloud.length / 2 }, (_, i) => [cloud[2 * i] ?? 0, cloud[2 * i + 1] ?? 0])),
        0,
      ),
    ),
  )

export function DiffusionSamplers() {
  const tokens = useTokens()
  const { values, set } = useParams({ ddimSteps: 20, odeSteps: 30, paths: true as boolean, arrows: false as boolean })
  const { ddimSteps, odeSteps, paths, arrows } = values
  const playback = usePlayback(REVERSE_FRAMES + 1, { fps: 60 })
  const k = Math.min(playback.frame, REVERSE_FRAMES)
  const t = timeOf(REVERSE_FRAMES - k, REVERSE_FRAMES)

  // DDPM does not depend on the controls: run once per mount.
  const ddpm = useMemo(() => discreteSamplerRun(MIX, 'ddpm', START, T, 'showcase-diffusion-reverse'), [])
  const ddim = useMemo(
    () => discreteSamplerRun(MIX, 'ddim', START, ddimSteps, 'showcase-diffusion-reverse'),
    [ddimSteps],
  )
  const flow = useMemo(() => probabilityFlowRun(MIX, START, odeSteps), [odeSteps])
  const runs = useMemo(
    () =>
      ({ DDPM: ddpm, DDIM: ddim, 'probability flow': flow }) satisfies Record<(typeof SAMPLERS)[number], SamplerRun>,
    [ddpm, ddim, flow],
  )

  const z = useMemo(() => densityAt(Math.max(t, 1e-3)), [t])
  const vectors = useMemo(() => (arrows ? scoreArrows(Math.max(t, 1e-3)) : []), [arrows, t])
  const ramp = useMemo(() => [...palette.sequential], [])

  const panels = useMemo(
    () =>
      SAMPLERS.map((name) => {
        const run = runs[name]
        const i = stateAt(run, t)
        const cloud = run.clouds[i] ?? []
        const now = {
          x: cloud.filter((_, j) => j % 2 === 0),
          y: cloud.filter((_, j) => j % 2 === 1),
        }
        let path: { x: number[]; y: number[] } | null = null
        if (paths) {
          const px: number[] = []
          const py: number[] = []
          const flats = run.clouds.slice(0, i + 1)
          for (let p = 0; p < PATHS; p++) {
            for (const f of flats) {
              px.push(f[2 * p] ?? NaN)
              py.push(f[2 * p + 1] ?? NaN)
            }
            px.push(NaN)
            py.push(NaN)
          }
          path = { x: px, y: py }
        }
        return { name, now, path, evaluations: run.evaluations[i] ?? 0 }
      }),
    [runs, t, paths],
  )
  const quality = useMemo(() => SAMPLERS.map((name) => meanLogDensity(runs[name].clouds.at(-1) ?? [])), [runs])

  const builders = useMemo(
    () =>
      panels.map(
        (p) => (fig: Figure) =>
          cartesian(
            [
              heatmap(z, {
                x: GX,
                y: GX,
                ramp,
                range: [FLOOR, 1.5],
                colourBar: false,
                opacity: 0.6,
                label: '$\\log p_t$',
              }),
              ...(p.path ? [lines([{ name: 'paths', ...p.path, colour: tokens.tab2, width: 0.8, opacity: 0.7 }])] : []),
              points([{ name: 'particles', ...p.now, colour: tokens.tab1, size: 4 }]),
              ...(vectors.length > 0 ? [vectorField(vectors, { colour: tokens.fg, head: 5, width: 1 })] : []),
            ],
            {
              figure: fig,
              title: p.name,
              aspect: 'equal',
              x: { label: '$x_1$', limits: BOX },
              y: { label: '$x_2$', limits: BOX },
            },
          ),
      ),
    [panels, z, ramp, vectors, tokens],
  )
  const build0 = useCallback((fig: Figure) => builders[0]?.(fig) ?? cartesian([], { figure: fig }), [builders])
  const build1 = useCallback((fig: Figure) => builders[1]?.(fig) ?? cartesian([], { figure: fig }), [builders])
  const build2 = useCallback((fig: Figure) => builders[2]?.(fig) ?? cartesian([], { figure: fig }), [builders])

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Reverse sampling: DDPM against DDIM against the probability-flow ODE"
      purpose="All three samplers start from the same noise and follow the same exact score back to the data; DDPM adds fresh noise every step and wanders, while DDIM and the probability-flow ODE are deterministic, travel smooth paths and need far fewer steps."
      playback={playback}
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap gap-3">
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
            <Toggle label="paths" value={paths} onChange={(v) => set({ paths: v })} />
            <Toggle label="score field at $t$" value={arrows} onChange={(v) => set({ arrows: v })} />
          </div>
          <Player controller={playback} stamp={(f) => `$t$ = ${f3(timeOf(REVERSE_FRAMES - f, REVERSE_FRAMES))}`} />
        </div>
      }
      readouts={panels.map((p, j) => ({
        label: p.name,
        value: `${p.evaluations} calls so far · final mean log p₀ ${f3(quality[j] ?? NaN)}`,
      }))}
      caption={`${PARTICLES} particles drawn once from $\\mathcal{N}(0, I)$ at $t = 1$ are carried to $t \\approx 0$ by each sampler, all driven by the mixture’s exact noise predictor (so no network is trained). DDPM: ancestral sampling over all ${T} steps of the discrete schedule; DDIM ($\\eta = 0$) on an evenly spaced subsequence; the probability-flow ODE of the VP SDE by RK4 (four predictor calls a step). The discrete step $k$ is drawn at time $k$/${T}, where its $\\bar{\\alpha}$ matches the SDE's. Particles are orange; green paths are drawn for ${PATHS} of them. The player opens at $t = 1$ and its ${REVERSE_FRAMES} frames run $t$ down to 0 on a square-law spacing, denser near the data. Background: $\\log p_t$ at the played time; arrows (toggle 'score field at $t$'): $\\nabla \\log p_t$, scaled so the longest spans 0.8 of the grid spacing. The readouts give the predictor calls so far and the average data log-density of the final particles. Lower the DDIM steps to 2–3 and its particles land between the modes.`}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
        <ResponsiveChart className="min-w-0" aspect={1} build={build0} />
        <ResponsiveChart className="min-w-0" aspect={1} build={build1} />
        <ResponsiveChart className="min-w-0" aspect={1} build={build2} />
      </div>
    </FigureFrame>
  )
}
