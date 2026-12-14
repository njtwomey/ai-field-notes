import { useCallback, useEffect, useMemo, useState } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  Toggle,
  useJob,
  useParams,
  usePlayback,
  useTokens,
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import type { StabiliserInput, StabiliserResult } from '../_shared/gan-runs'

type Objective = StabiliserInput['objective']
const OBJECTIVES: { value: Objective; label: string }[] = [
  { value: 'non-saturating', label: 'non-saturating' },
  { value: 'minimax', label: 'minimax' },
]

/** The last finished result of a job, kept while a new one runs. */
function useLastResult<R>(result: R | undefined): R | undefined {
  const [held, setHeld] = useState(result)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

/** A GAN on eight Gaussian modes with toggles for the stabilisers: R1, spectral normalisation and two time scales. */
export function StabiliserRing() {
  const t = useTokens()
  const { values, set } = useParams({
    objective: 'non-saturating' as Objective,
    r1: 0,
    spectral: false as boolean,
    ratio: 1,
    generatorRate: 0.005,
    steps: 1000,
    seed: 0,
  })
  const stages = useMemo(() => {
    const input: StabiliserInput = { ...values }
    return [
      contentStage<undefined, StabiliserResult>({
        name: 'training the GAN',
        module: 'generative-adversarial-networks/_shared/gan-runs',
        fn: 'stabiliserRun',
        input: () => input,
      }),
    ]
  }, [values])
  const job = useJob<StabiliserResult>({ stages, inputs: [values] })
  const run = useLastResult(job.phase === 'done' ? job.result : undefined)
  const checkpoints = run?.checkpoints ?? []
  const playback = usePlayback(Math.max(1, checkpoints.length), { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [run, pause, seek])
  const current = checkpoints[Math.min(playback.frame, checkpoints.length - 1)]

  const buildPlane = useCallback(
    (fig: Figure) => {
      const data = run?.data ?? []
      const fake = current?.samples ?? []
      return cartesian(
        [
          points(
            [
              { name: 'data', x: data.map((p) => p[0]!), y: data.map((p) => p[1]!), colour: t.tab0, size: 3 },
              { name: 'generated', x: fake.map((p) => p[0]!), y: fake.map((p) => p[1]!), colour: t.tab1, size: 4 },
            ].filter((s) => s.x.length > 0),
          ),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: '$x_1$', limits: [-3, 3] },
          y: { label: '$x_2$', limits: [-3, 3] },
        },
      )
    },
    [run, current, t],
  )
  const buildCoverage = useCallback(
    (fig: Figure) => {
      const steps = checkpoints.map((c) => c.step)
      const covered = checkpoints.map((c) => c.covered)
      return cartesian(
        [
          lines([
            { name: 'modes covered', x: steps, y: covered, colour: t.tab1 },
            ...(current
              ? [{ x: [current.step, current.step], y: [0, 8], colour: t.muted, dash: 'dashed' as const, width: 1 }]
              : []),
          ]),
        ],
        {
          figure: fig,
          x: { label: 'generator step', limits: [0, Math.max(1, values.steps)] },
          y: { label: 'modes covered (of 8)', limits: [0, 8] },
        },
      )
    },
    [checkpoints, current, values.steps, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Stabilisers on the eight-Gaussian ring"
      playback={playback}
      controls={
        <>
          <Choice
            label="generator loss"
            value={values.objective}
            options={OBJECTIVES}
            onChange={(v) => set({ objective: v })}
            width="auto"
          />
          <NumberField
            label="R1 weight $\gamma$"
            value={values.r1}
            onChange={(v) => set({ r1: v })}
            min={0}
            max={10}
            step={0.1}
            ladder={[0, 0.1, 1]}
          />
          <Toggle label="spectral normalisation in D" value={values.spectral} onChange={(v) => set({ spectral: v })} />
          <NumberField
            label="D rate / G rate"
            value={values.ratio}
            onChange={(v) => set({ ratio: v })}
            min={0.25}
            max={10}
            step={0.25}
            ladder={[1, 2, 4]}
          />
          <NumberField
            label="G learning rate"
            value={values.generatorRate}
            onChange={(v) => set({ generatorRate: v })}
            min={0.0001}
            max={0.02}
            step={0.0001}
            ladder={[0.001, 0.002, 0.005]}
          />
          <NumberField
            label="generator steps"
            value={values.steps}
            onChange={(v) => set({ steps: v })}
            min={100}
            max={3000}
            step={1}
            integer
            ladder={[500, 1000, 1500]}
          />
          <NumberField
            label="seed"
            value={values.seed}
            onChange={(v) => set({ seed: v })}
            min={0}
            max={999}
            step={1}
            integer
          />
          <div className="w-full">
            <Player controller={playback} stamp={(f) => `step ${checkpoints[f]?.step ?? 0}`} />
          </div>
        </>
      }
      readouts={[
        { label: 'step', value: current ? String(current.step) : '—' },
        { label: 'modes covered', value: current ? `${current.covered} / 8` : '—' },
        { label: 'samples within 0.3 of a mode', value: current ? formatNumber(current.highQuality) : '—' },
        ...(job.phase === 'running' ? [{ label: 'training', value: `${Math.round(100 * job.progress)}%` }] : []),
        ...(job.phase === 'error' ? [{ label: 'error', value: String(job.error) }] : []),
      ]}
      caption="A generator and a discriminator (two hidden layers of 32 units) trained with Adam on 400 points from eight Gaussian modes of spread 0.1 on a circle of radius 2. Left: the data (blue) and 240 generated points (orange) at the checkpoint played; the player opens at the first checkpoint. Right: modes covered over training (orange), with the played step dashed; a mode counts as covered when at least 1/16 of the generated points lie within 0.3 of its centre. The R1 weight, spectral normalisation of every discriminator layer and the ratio of the two learning rates (the two time-scale update rule) change the run; small GANs vary from seed to seed, so compare settings over several seeds."
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" square build={buildPlane} />
        <ResponsiveChart className="min-w-0" aspect={360 / 300} build={buildCoverage} />
      </div>
    </FigureFrame>
  )
}
