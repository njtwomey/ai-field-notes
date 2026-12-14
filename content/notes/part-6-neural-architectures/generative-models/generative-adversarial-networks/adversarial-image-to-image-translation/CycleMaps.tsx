import { useCallback, useEffect, useMemo, useState } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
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
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import type { CycleInput, CycleResult } from '../_shared/gan-runs'

const NUMBERS = ['1', '2', '3', '4', '5']

/** The last finished result of a job, kept while a new one runs. */
function useLastResult<R>(result: R | undefined): R | undefined {
  const [held, setHeld] = useState(result)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

/** CycleGAN between a bar and an arc: the learned map G, with and without the cycle-consistency loss. */
export function CycleMaps() {
  const t = useTokens()
  const { values, set } = useParams({ cycle: 2, generatorRate: 0.003, steps: 500, seed: 0 })
  const stages = useMemo(() => {
    const input: CycleInput = { ...values }
    return [
      contentStage<undefined, CycleResult>({
        name: 'training the two GANs',
        module: 'generative-adversarial-networks/_shared/gan-runs',
        fn: 'cycleRun',
        input: () => input,
      }),
    ]
  }, [values])
  const job = useJob<CycleResult>({ stages, inputs: [values] })
  const run = useLastResult(job.phase === 'done' ? job.result : undefined)
  const checkpoints = run?.checkpoints ?? []
  const playback = usePlayback(Math.max(1, checkpoints.length), { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [run, pause, seek])
  const current = checkpoints[Math.min(playback.frame, checkpoints.length - 1)]

  const build = useCallback(
    (fig: Figure) => {
      const a = run?.domainA ?? []
      const b = run?.domainB ?? []
      const marked = run?.marked ?? []
      const image = current?.markedImage ?? []
      const back = current?.roundTrip ?? []
      const translated = current?.translated ?? []
      const xs = (pts: number[][]) => pts.map((p) => p[0]!)
      const ys = (pts: number[][]) => pts.map((p) => p[1]!)
      return cartesian(
        [
          lines(
            marked.flatMap((m, i) => {
              const g = image[i]
              return g ? [{ x: [m[0]!, g[0]!], y: [m[1]!, g[1]!], colour: t.muted, width: 1 }] : []
            }),
          ),
          points(
            [
              { name: 'domain A (bar)', x: xs(a), y: ys(a), colour: t.tab0, size: 3 },
              { name: 'domain B (arc)', x: xs(b), y: ys(b), colour: t.tab1, size: 3 },
              { name: '$G(a)$, translated', x: xs(translated), y: ys(translated), colour: t.tab2, size: 4 },
              { name: 'marked points $a$', x: xs(marked), y: ys(marked), colour: t.fg, symbol: 'diamond', size: 9 },
              { name: 'their images $G(a)$', x: xs(image), y: ys(image), colour: t.fg, symbol: 'diamond', size: 9 },
              { name: 'round trips $F(G(a))$', x: xs(back), y: ys(back), colour: t.fg, symbol: 'cross', size: 9 },
              {
                x: xs(marked),
                y: ys(marked),
                labels: NUMBERS,
                symbol: 'none',
                labelPosition: 'bottom' as const,
                labelOffset: [0, 6] as const,
              },
              {
                x: xs(image),
                y: ys(image),
                labels: NUMBERS.slice(0, image.length),
                symbol: 'none',
                labelPosition: 'top' as const,
                labelOffset: [0, -6] as const,
              },
            ].filter((s) => s.x.length > 0),
          ),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: '$x_1$', limits: [-2.2, 2.2] },
          y: { label: '$x_2$', limits: [-2.2, 1.2] },
        },
      )
    },
    [run, current, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Unpaired translation from a bar to an arc"
      playback={playback}
      controls={
        <>
          <NumberField
            label="cycle weight $\lambda$"
            value={values.cycle}
            onChange={(v) => set({ cycle: v })}
            min={0}
            max={20}
            step={0.5}
            ladder={[0, 2, 10]}
          />
          <NumberField
            label="learning rate"
            value={values.generatorRate}
            onChange={(v) => set({ generatorRate: v })}
            min={0.0001}
            max={0.02}
            step={0.0001}
            ladder={[0.001, 0.003, 0.005]}
          />
          <NumberField
            label="training rounds"
            value={values.steps}
            onChange={(v) => set({ steps: v })}
            min={50}
            max={2000}
            step={1}
            integer
            ladder={[250, 500, 1000]}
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
            <Player controller={playback} stamp={(f) => `round ${checkpoints[f]?.step ?? 0}`} />
          </div>
        </>
      }
      readouts={[
        { label: 'round', value: current ? String(current.step) : '—' },
        {
          label: 'mean cycle error $\\lVert F(G(a)) - a \\rVert_1$',
          value: current ? formatNumber(current.cycleError) : '—',
        },
        ...(job.phase === 'running' ? [{ label: 'training', value: `${Math.round(100 * job.progress)}%` }] : []),
        ...(job.phase === 'error' ? [{ label: 'error', value: String(job.error) }] : []),
      ]}
      caption="Two unpaired point clouds: domain A is a horizontal bar (blue), domain B an arc (orange); no point of A is paired with a point of B. Two generators ($G$ from A to B, $F$ from B to A) and two least-squares discriminators train together; the translated bar $G(a)$ is green. Five marked points of the bar (ink diamonds 1 to 5) are joined to their images $G(a)$; ink crosses are their round trips $F(G(a))$. The player opens at the first checkpoint; play it to step through training. With $\lambda = 0$ the adversarial losses alone make $G(A)$ look like the arc but leave $F$ free, so round trips land far from where they started. With the cycle loss the round trips return to the marked points and the map keeps their order."
    >
      <div className="mx-auto w-full max-w-xl">
        <ResponsiveChart square build={build} />
      </div>
    </FigureFrame>
  )
}
