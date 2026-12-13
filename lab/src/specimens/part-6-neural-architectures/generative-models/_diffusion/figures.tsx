/**
 * Diffusion figures on a three-component 2-D mixture (`diffusion-run.ts`, composed from omai-engine): forward noising
 * under the linear and cosine schedules, DDPM against DDIM against the probability-flow ODE with the exact score, and a
 * learned noise predictor trained in the page's worker and sampled by DDIM.
 */
import { useCallback, useMemo } from 'react'
import { cartesian, lines, points, type Layer } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { workerStage } from 'omai-render/producer'
import {
  ControlPanel,
  DraggableLine,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  useJob,
  useParams,
  usePlayback,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import type { Params } from 'omai-engine/nn'
import { keyFromPath, normal } from 'omai-engine/random'
import { sampleDiffusion } from 'omai-engine/stochastic'
import { ravel, toArray } from 'omai-engine/tensor'
import {
  denoiserNet,
  discreteSampler,
  flowSampler,
  mixtureSamples,
  networkModel,
  SCHEDULES,
  SMALL,
  type DenoiserInput,
  type DenoiserRun,
  type SamplerFrames,
  type ScheduleId,
} from './diffusion-run'

type Tok = ReturnType<typeof useTokens>
const tab = (t: Tok, k: number) => [t.tab0, t.tab1, t.tab2, t.tab3, t.tab4, t.tab5, t.tab6, t.tab7][k % 8]
const fmt = (v: number | undefined) =>
  v !== undefined && Number.isFinite(v) ? formatNumber(Number(v.toPrecision(3))) : '—'

/** 600 draws from the mixture, shared by every figure. */
const DATA = mixtureSamples(600, 'lab-diffusion-data')
const RANGE: [number, number] = [-3.5, 3.5]
const cloud = (rows: readonly (readonly number[])[]) => ({
  x: rows.map((r) => r[0] ?? 0),
  y: rows.map((r) => r[1] ?? 0),
})
const DATA_XY = cloud(DATA)

/** A plane chart on [−3.5, 3.5]², equal aspect. */
const plane = (fig: Figure, layers: Layer[], title?: string) =>
  cartesian(layers, {
    figure: fig,
    aspect: 'equal',
    legend: false,
    ...(title ? { title } : {}),
    x: { label: 'x₁', limits: RANGE },
    y: { label: 'x₂', limits: RANGE },
  })

// ---------------------------------------------------------------------------------------------------------------------
// 1. Forward noising.

const TICKS = Array.from({ length: 101 }, (_, k) => k * 10)
const SCHEDULE_OPTIONS: readonly { value: ScheduleId; label: string }[] = [
  { value: 'linear', label: 'linear (Ho et al.)' },
  { value: 'cosine', label: 'cosine (Nichol & Dhariwal)' },
]
const alphaBar = (id: ScheduleId, step: number) => SCHEDULES[id].alpha(step / 1000) ** 2
/** √ᾱ and √(1 − ᾱ) of both schedules over the steps, for the right-hand panel. */
const SCALES = SCHEDULE_OPTIONS.map(({ value }) => ({
  name: value,
  signal: TICKS.map((s) => Math.sqrt(alphaBar(value, s))),
  noise: TICKS.map((s) => Math.sqrt(1 - alphaBar(value, s))),
}))
/** One fixed noise draw, so each point moves smoothly from its data position towards N(0, I). */
const EPS = toArray(normal(keyFromPath(0, 'lab-diffusion-eps'), [DATA.length, 2])) as number[][]

export function ForwardNoisingSpecimen() {
  const t = useTokens()
  const { values, set } = useParams({ schedule: 'linear' as ScheduleId })
  const playback = usePlayback(TICKS.length, { fps: 60 })
  const { pause, seek } = playback
  const k = Math.min(playback.frame, TICKS.length - 1)
  const step = TICKS[k] ?? 0
  const ab = alphaBar(values.schedule, step)
  const xt = useMemo(() => {
    const a = Math.sqrt(ab)
    const s = Math.sqrt(1 - ab)
    return cloud(
      DATA.map((r, i) => [a * (r[0] ?? 0) + s * (EPS[i]?.[0] ?? 0), a * (r[1] ?? 0) + s * (EPS[i]?.[1] ?? 0)]),
    )
  }, [ab])
  const buildCloud = useCallback(
    (fig: Figure) =>
      plane(fig, [points([{ name: 'x_t', ...xt, colour: tab(t, 0), size: 3, outline: false }])], `t = ${step}`),
    [xt, step, t],
  )
  const buildScales = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(
            SCALES.flatMap((c, slot) => [
              { name: `√ᾱ (${c.name})`, x: TICKS, y: c.signal, colour: tab(t, slot) },
              { name: `√(1 − ᾱ) (${c.name})`, x: TICKS, y: c.noise, colour: tab(t, slot), dash: 'dashed' as const },
            ]),
          ),
        ],
        { figure: fig, x: { label: 'step t', limits: [0, 1000] }, y: { label: 'scale', limits: [0, 1] } },
      ),
    [t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Forward noising of a 2-D mixture"
      purpose="The forward process shrinks the data by √ᾱ_t and adds noise of sd √(1 − ᾱ_t), so the mixture's modes blur into one standard normal; the cosine schedule keeps more signal early."
      playback={playback}
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · schedule" columns={1}>
            <Select
              label="schedule"
              value={values.schedule}
              options={SCHEDULE_OPTIONS}
              onChange={(v) => set({ schedule: v })}
            />
          </ControlPanel>
          <Player controller={playback} stamp={(i) => `t = ${TICKS[i] ?? 0}`} />
        </div>
      }
      readouts={[
        { label: 't', value: String(step) },
        { label: 'ᾱ_t', value: fmt(ab) },
        { label: 'SNR', value: fmt(ab / (1 - ab)) },
      ]}
      caption="600 mixture samples noised with one fixed draw ε, x_t = √ᾱ_t x₀ + √(1 − ᾱ_t) ε, T = 1000 (omai discreteSchedule of linearBetas or cosineBetas). Right: the signal (solid) and noise (dashed) scales of both schedules; drag the step line or play."
    >
      <div className="grid grid-cols-1 gap-2 md:grid-cols-[1fr_1.2fr]">
        <ResponsiveChart aspect={1} build={buildCloud} />
        <ResponsiveChart
          aspect={1.2}
          build={buildScales}
          overlay={
            <DraggableLine
              axis="x"
              value={step}
              onChange={(x) => {
                pause()
                seek(Math.max(0, Math.min(100, Math.round(x / 10))))
              }}
              min={0}
              max={1000}
              label="t"
            />
          }
        />
      </div>
    </FigureFrame>
  )
}

// ---------------------------------------------------------------------------------------------------------------------
// 2. DDPM against DDIM against the probability-flow ODE, with the exact score.

const FRAMES = 40
const PATHS = 12
const PARTICLES = 500
/** The shared start: 500 draws of N(0, I). */
const START = normal(keyFromPath(0, 'lab-diffusion-start'), [PARTICLES, 2])

type Run = { label: string; frames: SamplerFrames }
/** The kept state nearest a fraction f ∈ [0, 1] of a run. */
const indexAt = (run: Run, f: number) => Math.round(f * (run.frames.clouds.length - 1))

export function ReverseSamplingSpecimen() {
  const t = useTokens()
  const { values, set } = useParams({ ddimSteps: 50, odeSteps: 40 })
  const { ddimSteps, odeSteps } = values
  const playback = usePlayback(FRAMES + 1, { fps: 60 })
  const ddpm = useMemo(
    (): Run => ({
      label: 'DDPM (1000 steps)',
      frames: discreteSampler(SCHEDULES.linear, 'ddpm', START, 1000, FRAMES, 'lab-diffusion-ddpm'),
    }),
    [],
  )
  const ddim = useMemo(
    (): Run => ({
      label: `DDIM, η = 0 (${ddimSteps} steps)`,
      frames: discreteSampler(SCHEDULES.linear, 'ddim', START, ddimSteps, FRAMES, 'lab-diffusion-ddim'),
    }),
    [ddimSteps],
  )
  const ode = useMemo(
    (): Run => ({ label: `probability flow, RK4 (${odeSteps} steps)`, frames: flowSampler(START, odeSteps) }),
    [odeSteps],
  )
  const runs = [ddpm, ddim, ode]
  const f = Math.min(playback.frame, FRAMES) / FRAMES
  const builders = runs.map((run, slot) => (fig: Figure) => {
    const upto = run.frames.clouds.slice(0, indexAt(run, f) + 1)
    const now = upto.at(-1) ?? []
    return plane(
      fig,
      [
        points([{ name: 'data', ...DATA_XY, colour: t.muted, size: 3, opacity: 0.5, outline: false }]),
        points([{ name: run.label, ...cloud(now), colour: tab(t, slot), size: 3, outline: false }]),
        lines(
          Array.from({ length: PATHS }, (_, i) => ({
            name: 'paths',
            x: upto.map((c) => c[i]?.[0] ?? 0),
            y: upto.map((c) => c[i]?.[1] ?? 0),
            colour: tab(t, slot),
            width: 0.75,
          })),
        ),
      ],
      run.label,
    )
  })
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="DDPM against DDIM against the probability-flow ODE"
      purpose="Three samplers turn the same N(0, I) draws into mixture samples with its exact score: DDPM's paths are rough and need a thousand steps, DDIM and the probability-flow ODE follow smooth paths in tens."
      playback={playback}
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · step budgets" columns={2}>
            <NumberField
              label="DDIM steps"
              value={ddimSteps}
              onChange={(v) => set({ ddimSteps: v })}
              min={5}
              max={200}
              step={5}
              integer
            />
            <NumberField
              label="ODE steps (RK4)"
              value={odeSteps}
              onChange={(v) => set({ odeSteps: v })}
              min={5}
              max={100}
              step={5}
              integer
            />
          </ControlPanel>
          <Player controller={playback} stamp={(i) => `progress ${Math.round((100 * i) / FRAMES)}%`} />
        </div>
      }
      readouts={runs.map((r) => ({
        label: `${r.label}: predictor calls`,
        value: String(r.frames.evaluations.at(-1) ?? 0),
      }))}
      caption={`Left to right: ${runs.map((r) => r.label).join('; ')}. omai ddpmSampler and ddimSampler stepped from a shared start, and the probability-flow ODE of vpSde integrated by odeint with rk4, all driven by the mixture's exact score (grad of its noised log density; no training), 500 particles from the same N(0, I) draws, with ${PATHS} paths drawn; grey: data. Play from 0% (the noise) to 100% (the samples). The probability-flow ODE runs on the continuous VP SDE (β from 0.1 to 20), the others on the linear schedule with T = 1000.`}
    >
      <div className="grid grid-cols-1 gap-2 md:grid-cols-3">
        {builders.map((build, i) => (
          <ResponsiveChart key={runs[i]?.label ?? i} aspect={1} build={build} />
        ))}
      </div>
    </FigureFrame>
  )
}

// ---------------------------------------------------------------------------------------------------------------------
// 3. A learned denoiser.

const createWorker = () => new Worker(new URL('./denoiser.worker.ts', import.meta.url), { type: 'module' })

export function LearnedDenoiserSpecimen() {
  const t = useTokens()
  const { values, set } = useParams({ steps: 800, ddimSteps: 40 })
  const { steps, ddimSteps } = values
  // Training runs in the page's worker whenever the step count changes.
  const stages = useMemo(
    () => [
      workerStage<DenoiserInput, DenoiserRun>({ name: 'denoiser', createWorker, input: () => ({ steps, seed: 0 }) }),
    ],
    [steps],
  )
  const job = useJob<DenoiserRun>({ stages, inputs: [steps], active: true })
  const run = job.result ?? null
  const net = useMemo(() => denoiserNet(0), [])
  const unravel = useMemo(() => ravel(net.params).unravel, [net])
  const samples = useMemo(() => {
    if (!run) return null
    const params = unravel(run.params) as Params
    const out = sampleDiffusion(
      { schedule: SMALL, model: networkModel(net, params), shape: [500, 2], steps: ddimSteps, method: 'ddim' },
      keyFromPath(0, 'lab-diffusion-denoiser-samples'),
    )
    return cloud(toArray(out.x) as number[][])
  }, [run, unravel, net, ddimSteps])
  const busy = job.phase === 'running' ? `training… ${Math.round(100 * job.progress)}%` : undefined
  const buildLoss = useCallback(
    (fig: Figure) =>
      cartesian(
        run
          ? [lines([{ name: 'loss', x: run.step, y: run.loss, colour: tab(t, 0) }])]
          : [lines([{ x: [0, steps], y: [0, 0], colour: t.grid, width: 0.5 }])],
        {
          figure: fig,
          legend: false,
          ...(busy ? { title: busy } : {}),
          x: { label: 'training step' },
          y: { label: '‖ε − ε̂‖² per coordinate' },
        },
      ),
    [run, steps, busy, t],
  )
  const buildSamples = useCallback(
    (fig: Figure) =>
      plane(
        fig,
        [
          points([{ name: 'data', ...DATA_XY, colour: t.muted, size: 3, opacity: 0.5, outline: false }]),
          ...(samples ? [points([{ name: 'samples', ...samples, colour: tab(t, 1), size: 3, outline: false }])] : []),
        ],
        busy,
      ),
    [samples, busy, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A learned noise predictor"
      purpose="A small MLP trained to predict the added noise learns the data's score well enough that DDIM turns Gaussian draws into mixture samples; short training finds the modes but blurs them."
      controls={
        <ControlPanel title="1 · training and sampling" columns={2}>
          <NumberField
            label="training steps"
            value={steps}
            onChange={(v) => set({ steps: v })}
            min={1}
            max={10000}
            step={1}
            integer
            ladder={[200, 800, 2000]}
          />
          <NumberField
            label="DDIM steps"
            value={ddimSteps}
            onChange={(v) => set({ ddimSteps: v })}
            min={5}
            max={200}
            step={5}
            integer
          />
        </ControlPanel>
      }
      readouts={[{ label: 'final loss', value: fmt(run?.loss.at(-1)) }]}
      caption="The page's worker trains an MLP (11 → 32 → 32 → 2, ReLU, on x and sinusoidal features of the noise level) on the 600 mixture points of the figures above: diffusionBatch minibatches of 128, weightedDiffusionLoss with ε-prediction, Adam at 0.01 falling linearly to a tenth, T = 100 linear betas up to 0.2. omai sampleDiffusion (DDIM) then draws with the trained network on the page. Left: the ε-prediction loss; right: 500 samples (colour) over the training data (grey)."
    >
      <div className="grid grid-cols-1 gap-2 md:grid-cols-2">
        <ResponsiveChart aspect={1.2} build={buildLoss} />
        <ResponsiveChart aspect={1} build={buildSamples} />
      </div>
    </FigureFrame>
  )
}
