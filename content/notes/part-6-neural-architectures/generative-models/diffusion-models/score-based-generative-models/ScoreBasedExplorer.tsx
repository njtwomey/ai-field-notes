import { useCallback, useEffect, useMemo } from 'react'
import { cartesian, heatmap, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  useParams,
  usePlayback,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import palette from '@design/palette.json'
import { odeint, rk4 } from 'omai-engine/dynamics/ode'
import { foldIn, Generator, keyFromPath } from 'omai-engine/random'
import {
  ddimSampler,
  discreteSchedule,
  gaussianMixtureTruth,
  linearBetas,
  probabilityFlow,
  reverseSde,
  sdeint,
  vpSde,
  type SamplerState,
} from 'omai-engine/stochastic'
import { exp, linspace, toArray, toFlat, type Value } from 'omai-engine/tensor'
import { nullTracer, startRun, stepContext } from 'omai-engine/trace'

/** Three isotropic components (standard deviations 0.25, 0.25 and 0.3); the truth gives the exact noised score. */
const MIXTURE = gaussianMixtureTruth({
  weights: [0.35, 0.35, 0.3],
  means: [
    [-1.2, -1.0],
    [1.2, -0.8],
    [0.0, 1.4],
  ],
  stds: [0.25, 0.25, 0.3],
})

const G = 32
const GX = Array.from({ length: G }, (_, i) => -3 + (6 * (i + 0.5)) / G)
const GRID_ROWS = GX.flatMap((y) => GX.map((x) => [x, y]))

const SDE = vpSde()
const VP = SDE.schedule
const score = (t: number, y: Value) => MIXTURE.score(y, VP, t)
const T = 100
/** DDPM's discrete schedule of T steps (betas 0.1 / T to 20 / T), step k at time k / T. */
const SCHEDULE = discreteSchedule(linearBetas(T, { start: 0.1 / T, end: 20 / T }))
const STEPS = 30
/** The continuous samplers run from t = 1 to t = END (the score is singular at t = 0) in STEPS equal steps. */
const END = 1e-3
const TIMES = toFlat(linspace(1, END, STEPS + 1))
/** DDIM's levels: STEPS evenly spaced whole steps from T down to 1, then 0, as times on the schedule's axis. */
const DDIM_TIMES = [...Array.from({ length: STEPS }, (_, i) => Math.round(T - (i * (T - 1)) / (STEPS - 1)) / T), 0]
const STEP_KEY = keyFromPath(0, 'sampler-stepping')

type Sampler = 'ode' | 'sde' | 'ddim'
const SAMPLERS: { value: Sampler; label: string }[] = [
  { value: 'ode', label: 'probability flow ODE (RK4)' },
  { value: 'sde', label: 'reverse VP SDE (Euler–Maruyama)' },
  { value: 'ddim', label: 'DDIM ($\\eta = 0$)' },
]

export function ScoreBasedExplorer() {
  const tokens = useTokens()
  const { values, set } = useParams({ sampler: 'ode' as Sampler, particles: 40 })
  const samplerChoice = values.sampler
  const numParticles = values.particles

  // Pre-generate reverse trajectories from noise t=1 down to t=0
  // Every sampler starts from the same draw from N(0, I); each entry is the particles [n][2] after a step.
  const trajectories = useMemo((): number[][][] => {
    const points = new Generator(keyFromPath(0, 'score-particles')).normal([numParticles, 2])

    if (samplerChoice === 'ode') {
      // The probability-flow ODE by classical RK4 in equal steps of time.
      const ys = odeint(probabilityFlow(SDE, score), points, TIMES, { method: rk4({ dt: (1 - END) / STEPS }) })
      return toArray(ys) as number[][][]
    }
    if (samplerChoice === 'sde') {
      // The reverse-time SDE by Euler-Maruyama, in the time s = 1 - t.
      const paths = sdeint(
        STEP_KEY,
        reverseSde(SDE, score, 1),
        points,
        TIMES.map((t) => 1 - t),
        { method: 'euler' },
      )
      const values = toArray(paths.values) as number[][][]
      return TIMES.map((_, k) => values.map((path) => path[k]))
    }
    // DDIM (eta = 0) on the discrete schedule, stepped by hand from the shared start.
    const sampler = ddimSampler({
      schedule: SCHEDULE,
      model: MIXTURE.model(SCHEDULE, 'epsilon'),
      shape: [numParticles, 2],
      steps: STEPS,
      times: DDIM_TIMES,
    })
    const run = startRun(nullTracer, { name: sampler.name, seed: null, config: sampler.config })
    let state: SamplerState = { ...sampler.init(STEP_KEY), x: points, x0Hat: points }
    const states = [toArray(state.x) as number[][]]
    for (let t = 0; t < STEPS; t++) {
      state = sampler.step(state, stepContext(t, foldIn(STEP_KEY, t), run))
      states.push(toArray(state.x) as number[][])
    }
    return states
  }, [samplerChoice, numParticles])

  const numSteps = trajectories.length
  const playback = usePlayback(Math.max(1, numSteps), { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [trajectories, pause, seek])
  const currentStep = Math.min(playback.frame, Math.max(0, numSteps - 1))
  const currentT = numSteps > 1 ? 1 - currentStep / (numSteps - 1) : 0

  // Continuous smoothed density raster p_t(x)
  const densityLayer = useMemo(() => {
    const p = toFlat(exp(MIXTURE.logDensity(GRID_ROWS, VP, currentT)))
    const z = GX.map((_, i) => p.slice(i * G, (i + 1) * G))
    return heatmap(z, { x: GX, y: GX, ramp: palette.sequential, label: '$p_t(x)$' })
  }, [currentT])

  // Particle path history for trace lines, as one curve broken by NaN
  const paths = useMemo(() => {
    const x: number[] = []
    const y: number[] = []
    const P = Math.min(15, numParticles)
    for (let p = 0; p < P; p++) {
      for (let s = 0; s <= currentStep; s++) {
        x.push(trajectories[s][p][0])
        y.push(trajectories[s][p][1])
      }
      x.push(NaN)
      y.push(NaN)
    }
    return { x, y }
  }, [trajectories, currentStep, numParticles])

  const build = useCallback(
    (fig: Figure) => {
      const rows = trajectories[currentStep] ?? []
      return cartesian(
        [
          densityLayer,
          lines([{ ...paths, colour: tokens.tab0, width: 1, opacity: 0.45 }]),
          ...(rows.length > 0
            ? [points([{ x: rows.map((p) => p[0]), y: rows.map((p) => p[1]), colour: tokens.tab1, size: 6 }])]
            : []),
        ],
        {
          figure: fig,
          x: { label: '$x_1$', limits: [-3, 3] },
          y: { label: '$x_2$', limits: [-3, 3] },
        },
      )
    },
    [densityLayer, paths, trajectories, currentStep, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Reverse-time sampling with the exact score: SDE, probability flow ODE and DDIM"
      purpose="All three samplers carry the same Gaussian noise to the three-component mixture by following its score; the SDE adds fresh noise at every step, the ODE and DDIM do not."
      caption={`Particles drawn once from $\\mathcal{N}(0, I)$ at $t = 1$ are carried to $t \\approx 0$ by the chosen sampler in ${STEPS} steps, using the exact score of a three-component Gaussian mixture under the variance-preserving SDE ($\\beta$ from 0.1 to 20), so no network is trained. Background: the noised density $p_t$ at the played time. The probability flow ODE (classical RK4, four score evaluations a step) and DDIM ($\\eta = 0$, on a 100-step discrete schedule) are deterministic and travel smooth paths; the reverse SDE (Euler–Maruyama) injects fresh noise at every step, so its paths jitter. The particles are orange; blue paths are drawn for up to 15 of them. The player opens at $t = 1$; play it to run the sampler.`}
      playback={playback}
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap gap-3">
            <Select label="sampler" value={samplerChoice} options={SAMPLERS} onChange={(v) => set({ sampler: v })} />
            <NumberField
              label="particles"
              value={numParticles}
              onChange={(v) => set({ particles: v })}
              min={5}
              max={120}
              step={1}
              integer
              ladder={[20, 40, 80]}
            />
          </div>
          <Player controller={playback} stamp={(f) => `step ${f} / ${Math.max(1, numSteps - 1)}`} />
        </div>
      }
      readouts={[
        { label: 'time t', value: formatNumber(Number(currentT.toFixed(2))) },
        { label: 'noise scale $\\sigma(t)$', value: formatNumber(Number(VP.sigma(currentT).toFixed(3))) },
        { label: 'signal scale $\\alpha(t)$', value: formatNumber(Number(VP.alpha(currentT).toFixed(3))) },
        { label: 'step', value: `${currentStep} / ${Math.max(1, numSteps - 1)}` },
      ]}
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.1} build={build} />
    </FigureFrame>
  )
}
