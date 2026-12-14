import { useCallback, useEffect, useMemo, useState } from 'react'
import palette from '@design/palette.json'
import { cartesian, heatmap, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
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
import { contentStage } from '@/workers/stage'
import type { GanDataset, GanGame, GanInput, GanResult } from './gan.stage'

const DATASETS: { value: GanDataset; label: string }[] = [
  { value: 'ring', label: '8 Gaussians on a ring (mode collapse test)' },
  { value: 'pinwheel', label: 'Pinwheel (5 spiral arms)' },
  { value: 'moons', label: 'Two moons' },
  { value: 'spirals', label: 'Two spirals' },
]

const GAMES: { value: GanGame; label: string }[] = [
  { value: 'non-saturating', label: 'Non-saturating (standard GAN: $\\max \\log D(G(z))$)' },
  { value: 'minimax', label: 'Minimax (original: $\\min \\log(1 - D(G(z)))$)' },
  { value: 'wasserstein', label: 'Wasserstein + GP (WGAN-GP)' },
  { value: 'hinge', label: 'Hinge GAN' },
]

/** The last finished result of a job, kept while a new one runs. */
function useLastResult<R>(result: R | undefined): R | undefined {
  const [held, setHeld] = useState(result)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

export function GanExplorer() {
  const { values, set } = useParams({
    dataset: 'ring' as GanDataset,
    game: 'non-saturating' as GanGame,
    criticSteps: 2,
    steps: 200,
  })
  const t = useTokens()

  // Training runs in the stage worker; a change of any setting replaces the run.
  const stages = useMemo(() => {
    const input: GanInput = { ...values, seed: 42 }
    return [
      contentStage<undefined, GanResult>({
        name: 'training the GAN',
        module: 'generative-adversarial-network/gan',
        fn: 'trainGan',
        input: () => input,
      }),
    ]
  }, [values])
  const job = useJob<GanResult>({ stages, inputs: [values] })
  const run = useLastResult(job.phase === 'done' ? job.result : undefined)
  const checkpoints = run?.checkpoints ?? []

  const playback = usePlayback(Math.max(1, checkpoints.length), { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [run, pause, seek])
  const current = checkpoints[Math.min(playback.frame, checkpoints.length - 1)]
  const probability = values.game === 'non-saturating' || values.game === 'minimax'

  // The field is memoised apart from the build, so a frame change repaints only what moved.
  const field = useMemo(() => {
    if (!run || !current) return null
    const v = current.field.flat()
    const centre = probability ? 0.5 : 0
    const half = Math.max(1e-9, ...v.map((f) => Math.abs(f - centre)))
    return heatmap(current.field, {
      x: run.gridX,
      y: run.gridX,
      ramp: [...palette.diverging.negative, palette.diverging.midpoint[t.mode], ...palette.diverging.positive],
      centre,
      range: [centre - half, centre + half],
      label: probability ? '$D(x)$' : 'critic score',
    })
  }, [run, current, probability, t.mode])

  const buildPlane = useCallback(
    (fig: Figure) => {
      const box = run?.box ?? 3.5
      const real = (run?.data ?? []).slice(0, 200)
      const fake = current?.samples ?? []
      return cartesian(
        [
          ...(field ? [field] : []),
          points(
            [
              { name: 'real data', x: real.map((p) => p[0]), y: real.map((p) => p[1]), colour: t.tab0, size: 4 },
              { name: 'generated', x: fake.map((p) => p[0]), y: fake.map((p) => p[1]), colour: t.tab1, size: 5 },
            ].filter((s) => s.x.length > 0),
          ),
        ],
        {
          figure: fig,
          title: 'Real data, generator samples & discriminator field',
          aspect: 'equal',
          x: { label: '$x_1$', limits: [-box, box] },
          y: { label: '$x_2$', limits: [-box, box] },
        },
      )
    },
    [run, current, field, t],
  )
  const buildLosses = useCallback(
    (fig: Figure) => {
      const g = run?.generatorLoss ?? []
      const c = run?.criticLoss ?? []
      const steps = g.map((_, i) => i)
      const all = [...g, ...c].filter(Number.isFinite)
      const lo = Math.min(0, ...all)
      const hi = Math.max(4, ...all)
      return cartesian(
        [
          lines([
            { name: 'generator loss', x: steps, y: g, colour: t.tab0 },
            { name: 'critic loss', x: steps, y: c, colour: t.tab1 },
            ...(current
              ? [{ x: [current.step, current.step], y: [lo, hi], colour: t.muted, dash: 'dashed' as const, width: 1 }]
              : []),
          ]),
        ],
        {
          figure: fig,
          title: 'Adversarial training losses',
          x: { label: 'Generator step', limits: [0, Math.max(1, g.length)] },
          y: { label: 'Loss', limits: [lo, hi] },
        },
      )
    },
    [run, current, t],
  )

  const genLoss = run && current ? run.generatorLoss[Math.min(run.generatorLoss.length - 1, current.step)] : undefined

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Generative Adversarial Network (GAN) Adversarial Dynamics"
      playback={playback}
      controls={
        <>
          <Select
            label="Target distribution"
            value={values.dataset}
            options={DATASETS}
            onChange={(v) => set({ dataset: v })}
          />
          <Select
            label="Adversarial objective"
            value={values.game}
            options={GAMES}
            onChange={(v) => set({ game: v })}
          />
          <NumberField
            label="Critic steps / G step"
            value={values.criticSteps}
            onChange={(v) => set({ criticSteps: v })}
            min={1}
            max={10}
            step={1}
            integer
            ladder={[1, 2, 5]}
          />
          <NumberField
            label="Training updates"
            value={values.steps}
            onChange={(v) => set({ steps: v })}
            min={20}
            max={2000}
            step={1}
            integer
            ladder={[100, 200, 400]}
          />
          <div className="w-full">
            <Player controller={playback} stamp={(f) => `step ${checkpoints[f]?.step ?? 0}`} />
          </div>
        </>
      }
      readouts={[
        { label: 'Current step', value: current ? String(current.step) : '—' },
        { label: 'Modes covered', value: current ? `${current.coverage.hit} / ${current.coverage.modes}` : '—' },
        { label: 'Generator loss', value: genLoss === undefined ? '—' : formatNumber(genLoss) },
        { label: 'Critic steps', value: String(values.criticSteps) },
        ...(job.phase === 'running' ? [{ label: 'training', value: `${Math.round(100 * job.progress)}%` }] : []),
        ...(job.phase === 'error' ? [{ label: 'error', value: String(job.error) }] : []),
      ]}
      caption="Interactive Generative Adversarial Network training (Goodfellow et al., 2014; Arjovsky et al., 2017). Left: real data points (blue) and generator samples (orange) over the discriminator surface $D(x)$, or the critic score for WGAN-GP and hinge. Right: the generator (blue) and critic (orange) losses across training, with the played step dashed. The player opens at the first checkpoint; play it to step through training. In minimax with a strong critic, vanishing gradients can stall the generator off data modes, while non-saturating and WGAN-GP losses maintain strong gradients toward modes."
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={360 / 300} build={buildPlane} />
        <ResponsiveChart className="min-w-0" aspect={360 / 300} build={buildLosses} />
      </div>
    </FigureFrame>
  )
}
