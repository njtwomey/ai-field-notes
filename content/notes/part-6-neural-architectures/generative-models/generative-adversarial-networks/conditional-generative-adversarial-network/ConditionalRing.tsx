import { useCallback, useEffect, useMemo, useState } from 'react'
import { cartesian, points } from 'omai-render/charts'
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
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import type { ConditionalInput, ConditionalResult, Conditioning } from '../_shared/gan-runs'

const MODES: { value: Conditioning; label: string }[] = [
  { value: 'none', label: 'no label (unconditional)' },
  { value: 'concatenate', label: 'concatenate one-hot' },
  { value: 'projection', label: 'projection discriminator' },
  { value: 'auxiliary', label: 'auxiliary classifier (AC-GAN)' },
]

/** The last finished result of a job, kept while a new one runs. */
function useLastResult<R>(result: R | undefined): R | undefined {
  const [held, setHeld] = useState(result)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

/** A class-conditional GAN on six modes in three classes, with the four ways of giving the discriminator the label. */
export function ConditionalRing() {
  const t = useTokens()
  const { values, set } = useParams({
    conditioning: 'projection' as Conditioning,
    generatorRate: 0.005,
    steps: 600,
    seed: 0,
  })
  const stages = useMemo(() => {
    const input: ConditionalInput = { ...values }
    return [
      contentStage<undefined, ConditionalResult>({
        name: 'training the conditional GAN',
        module: 'generative-adversarial-networks/_shared/gan-runs',
        fn: 'conditionalRun',
        input: () => input,
      }),
    ]
  }, [values])
  const job = useJob<ConditionalResult>({ stages, inputs: [values] })
  const run = useLastResult(job.phase === 'done' ? job.result : undefined)
  const checkpoints = run?.checkpoints ?? []
  const playback = usePlayback(Math.max(1, checkpoints.length), { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [run, pause, seek])
  const current = checkpoints[Math.min(playback.frame, checkpoints.length - 1)]
  const colours = useMemo(() => [t.tab0, t.tab1, t.tab2], [t])

  const build = useCallback(
    (fig: Figure) => {
      const data = run?.data ?? []
      const sets = [
        {
          name: 'data (labels 0, 1, 2 at alternate modes)',
          x: data.map((p) => p[0]!),
          y: data.map((p) => p[1]!),
          colour: t.muted,
          size: 3,
        },
        ...(current?.samples ?? []).map((pts, k) => ({
          name: `generated with label ${k}`,
          x: pts.map((p) => p[0]!),
          y: pts.map((p) => p[1]!),
          colour: colours[k] ?? t.fg,
          size: 5,
        })),
        // Class numbers beside the modes, from the data's labels.
        ...[0, 1, 2, 3, 4, 5].map((j) => {
          const angle = (2 * Math.PI * j) / 6
          return {
            x: [2.55 * Math.cos(angle)],
            y: [2.55 * Math.sin(angle)],
            labels: [String(j % 3)],
            symbol: 'none',
            labelPosition: 'inside' as const,
            colour: t.fg,
          }
        }),
      ].filter((s) => s.x.length > 0)
      return cartesian([points(sets)], {
        figure: fig,
        aspect: 'equal',
        x: { label: '$x_1$', limits: [-3, 3] },
        y: { label: '$x_2$', limits: [-3, 3] },
      })
    },
    [run, current, colours, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A class-conditional GAN on a three-class ring"
      playback={playback}
      controls={
        <>
          <Choice
            label="how D sees the label"
            value={values.conditioning}
            options={MODES}
            onChange={(v) => set({ conditioning: v })}
            width="auto"
          />
          <NumberField
            label="learning rate"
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
            ladder={[300, 600, 1200]}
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
        {
          label: 'share on own class (labels 0 / 1 / 2)',
          value: current ? current.onClass.map((v) => formatNumber(v)).join(' / ') : '—',
        },
        { label: 'modes reached per label (of 2)', value: current ? current.modesHit.join(' / ') : '—' },
        ...(job.phase === 'running' ? [{ label: 'training', value: `${Math.round(100 * job.progress)}%` }] : []),
        ...(job.phase === 'error' ? [{ label: 'error', value: String(job.error) }] : []),
      ]}
      caption="Six Gaussian modes on a circle of radius 2, labelled 0, 1, 2, 0, 1, 2 in turn (numbers outside the circle), so each class owns two opposite modes. The generator takes noise and a one-hot label; 80 points are generated for each label from the same noise (blue, orange and green for labels 0, 1 and 2; grey: data). The player opens at the first checkpoint; play it to step through training. 'Share on own class' counts generated points within 0.3 of one of their label's modes; 'modes reached' counts the label's modes that hold at least a fifth of them. Without the label every class gets the same samples; with it, each label's points move to its own modes. A label can still collapse onto one of its two modes."
    >
      <div className="mx-auto w-full max-w-xl">
        <ResponsiveChart square build={build} />
      </div>
    </FigureFrame>
  )
}
