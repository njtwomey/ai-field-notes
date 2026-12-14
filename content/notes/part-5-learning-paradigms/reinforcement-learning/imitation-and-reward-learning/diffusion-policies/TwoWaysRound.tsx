import { useCallback, useEffect, useMemo, useState } from 'react'
import { cartesian, lines, points, polygons } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  Player,
  ResponsiveChart,
  useJob,
  useParams,
  usePlayback,
  useTokens,
} from 'omai-render/react'
import { contentStage } from '@/workers/stage'
import {
  actionMixture,
  type DiffusionPolicyInput,
  denoise,
  demonstrations,
  GOAL,
  GOAL_RADIUS,
  meanAction,
  OBSTACLE,
  type Rollout,
  START,
} from '../_shared/diffusion-policy'
import { useLastResult } from '../_shared/figure'

type Rollouts = { readonly regression: Rollout; readonly diffusion: Rollout[] }

const SAMPLES = 200
const circle = (cx: number, cy: number, r: number) =>
  Array.from({ length: 48 }, (_, i): [number, number] => [
    cx + r * Math.cos((2 * Math.PI * i) / 48),
    cy + r * Math.sin((2 * Math.PI * i) / 48),
  ])

/**
 * A regression policy and a diffusion policy cloned from the same two-sided demonstrations
 * (`../_shared/diffusion-policy`): rollouts from the start (stage worker), and the DDPM denoising of the action at a
 * draggable state, step by step.
 */
export function TwoWaysRound() {
  const t = useTokens()
  const { values, set } = useParams({ demos: 10, bandwidth: 0.25, rollouts: 8, steps: 20, seed: 1 })
  const { demos, bandwidth, rollouts, steps, seed } = values
  const [query, setQuery] = useState<[number, number]>([0, 0.6])

  const data = useMemo(() => demonstrations(demos, seed), [demos, seed])
  const stages = useMemo(
    () => [
      contentStage<undefined, Rollouts>({
        name: 'rolling out',
        module: 'imitation-and-reward-learning/_shared/diffusion-policy',
        fn: 'policyRollouts',
        input: (): DiffusionPolicyInput => ({ demos, bandwidth, rollouts, denoisingSteps: steps, seed }),
      }),
    ],
    [demos, bandwidth, rollouts, steps, seed],
  )
  const job = useJob<Rollouts>({ stages, inputs: [stages] })
  const result = useLastResult(job.phase === 'done' ? job.result : undefined)
  const running = job.phase === 'running'

  const trace = useMemo(
    () => denoise(data.pairs, query, bandwidth, SAMPLES, steps, seed),
    [data, query, bandwidth, steps, seed],
  )
  const components = useMemo(() => actionMixture(data.pairs, query, bandwidth), [data, query, bandwidth])
  const mean = useMemo(() => meanAction(data.pairs, query, bandwidth), [data, query, bandwidth])
  const walk = usePlayback(trace.length, { fps: 60 })
  const { pause, seek } = walk
  useEffect(() => {
    pause()
    seek(0)
  }, [trace, pause, seek])
  const k = Math.min(walk.frame, trace.length - 1)
  const cloud = trace[k]

  const buildScene = useCallback(
    (fig: Figure) => {
      const dx = data.demos.flatMap((d) => [...d.x, Number.NaN])
      const dy = data.demos.flatMap((d) => [...d.y, Number.NaN])
      const layers = [
        polygons([
          { name: 'obstacle', points: circle(OBSTACLE.x, OBSTACLE.y, OBSTACLE.r), colour: t.fg, opacity: 0.5 },
        ]),
        polygons([
          {
            name: 'goal',
            points: circle(GOAL[0], GOAL[1], GOAL_RADIUS),
            colour: t.tab0,
            opacity: 0.15,
            dash: 'dashed',
          },
        ]),
        lines([{ name: 'demonstrations', x: dx, y: dy, colour: t.muted, width: 1 }]),
      ]
      if (result) {
        layers.push(
          lines([
            ...result.diffusion.map((r, i) => ({
              name: i === 0 ? 'diffusion policy' : `diffusion policy ${i + 1}`,
              x: r.x,
              y: r.y,
              colour: t.tab2,
              width: 1.2,
            })),
            { name: 'regression policy', x: result.regression.x, y: result.regression.y, colour: t.tab1, width: 2.5 },
          ]),
        )
      }
      layers.push(
        points([
          {
            x: [START[0], GOAL[0]],
            y: [START[1] - 0.2, GOAL[1]],
            labels: ['start', 'goal'],
            labelPosition: 'inside',
            labelColour: t.fg,
            symbol: 'none',
          },
        ]),
      )
      return cartesian(layers, {
        figure: fig,
        aspect: 'equal',
        x: { label: '$x$', limits: [-2, 2] },
        y: { label: '$y$', limits: [-0.5, 3.5] },
      })
    },
    [data, result, t],
  )
  const buildActions = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([
            {
              name: 'demonstrated actions nearby',
              x: components.means.map((m) => m[0]),
              y: components.means.map((m) => m[1]),
              colour: t.muted,
              size: 6,
            },
          ]),
          points([{ name: `samples at step ${k}`, x: cloud.x, y: cloud.y, colour: t.tab2, size: 3, opacity: 0.6 }]),
          points([
            { name: 'regression action', x: [mean[0]], y: [mean[1]], colour: t.fg, symbol: 'diamond', size: 11 },
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: 'action, sideways', limits: [-2, 2] },
          y: { label: 'action, forwards', limits: [-2, 2] },
        },
      ),
    [components, cloud, mean, k, t],
  )

  const reached = result ? result.diffusion.filter((r) => r.outcome === 'goal').length : 0
  const left = cloud.x.filter((v) => v < 0).length / cloud.x.length
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Averaging the two ways round an obstacle, and sampling one"
      caption="Demonstrations (grey) go round the obstacle on the left and on the right equally often. Both policies are cloned from the same (state, action) pairs, where the action is the robot's heading and the robot moves a tenth of it per step. The demonstrated action distribution at a state is a mixture of the actions demonstrated nearby. The regression policy acts with its mean, the action a network trained on squared error converges to: left and right cancel, and it drives into the obstacle (orange). The diffusion policy draws its action by DDPM denoising with the mixture's exact noise prediction; its rollouts (green) commit to one side. Right: at the state under the handle, the demonstrated actions nearby (grey), the regression action (diamond) and 200 action samples after $k$ of the denoising steps; step 0 is pure Gaussian noise. Drag the amber handle in the left panel to move the state; step through the denoising with the player."
      controls={
        <>
          <NumberField
            label="demonstrations"
            value={demos}
            onChange={(v) => set({ demos: v })}
            min={2}
            max={60}
            step={2}
            integer
            ladder={[2, 10, 40]}
          />
          <NumberField
            label="kernel bandwidth"
            value={bandwidth}
            onChange={(v) => set({ bandwidth: v })}
            min={0.05}
            max={1}
            step={0.05}
            ladder={[0.1, 0.25, 0.5]}
          />
          <NumberField
            label="diffusion rollouts"
            value={rollouts}
            onChange={(v) => set({ rollouts: v })}
            min={1}
            max={30}
            step={1}
            integer
            ladder={[1, 8, 20]}
          />
          <NumberField
            label="denoising steps"
            value={steps}
            onChange={(v) => set({ steps: v })}
            min={2}
            max={100}
            step={1}
            integer
            ladder={[5, 20, 50]}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={99} step={1} integer />
          <span className="text-xs text-muted-foreground">
            {running ? `rolling out: ${Math.round(job.progress * 100)}%` : ''}
          </span>
          <div className="w-full">
            <Player controller={walk} stamp={(i) => `denoising step ${i} of ${trace.length - 1}`} />
          </div>
        </>
      }
      readouts={[
        { label: 'regression rollout', value: result ? result.regression.outcome : '–' },
        { label: 'diffusion rollouts at the goal', value: result ? `${reached} of ${result.diffusion.length}` : '–' },
        { label: 'samples heading left at step $k$', value: `${Math.round(left * 100)}%` },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2" style={{ opacity: running ? 0.85 : 1 }}>
        <ResponsiveChart
          className="min-w-0"
          square
          build={buildScene}
          overlay={
            <DraggablePoints
              points={[query]}
              labels={['state']}
              colour={() => t.tab3}
              constrain={inBox([-1.9, 1.9], [-0.4, 3.4])}
              onChange={(pts) => {
                const p = pts[0]
                if (p) setQuery([p[0], p[1]])
              }}
            />
          }
        />
        <ResponsiveChart className="min-w-0" square build={buildActions} />
      </div>
    </FigureFrame>
  )
}
