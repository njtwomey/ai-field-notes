import { useCallback, useEffect, useMemo, useState } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  chain,
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  onGrid,
  Player,
  ResponsiveChart,
  useJob,
  useParams,
  usePlayback,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import type { PendulumState } from 'omai-engine/environments'
import { contentStage } from '@/workers/stage'
import { phasePath, useLastResult } from '../_shared/figure'
import { expertPolicy, GRID_OMEGA, GRID_THETA, HORIZON, rollout } from '../_shared/pendulum-imitation'
import type { CloneInput, CloneStudy } from '../_shared/pendulum-imitation.stage'

const STEP = Math.PI / 6
const TESTS = 20
const SECONDS = Array.from({ length: HORIZON }, (_, t) => (t + 1) * 0.05)

/**
 * Behavioural cloning on Pendulum-v1: an MLP fitted by squared error to the torques of a swing-up expert (energy
 * pumping, then LQR balance) on the states of a few expert episodes, then run on its own. Trained in the stage worker
 * (`pendulum-imitation.stage.ts`); the expert's episode from the dragged start is computed here.
 */
export function PendulumCloning() {
  const t = useTokens()
  const { values, set } = useParams({ demos: 4, steps: 300, rate: 0.01, seed: 1 })
  const { demos, steps, rate, seed } = values
  const [start, setStart] = useState<[number, number]>([-Math.PI, 0])

  const stages = useMemo(
    () => [
      contentStage<undefined, CloneStudy>({
        name: 'cloning the expert',
        module: 'imitation-and-reward-learning/_shared/pendulum-imitation',
        fn: 'cloneStudy',
        input: (): CloneInput => ({ episodes: demos, steps, learningRate: rate, hidden: 64, seed, tests: TESTS }),
      }),
    ],
    [demos, steps, rate, seed],
  )
  const job = useJob<CloneStudy>({ stages, inputs: [stages] })
  const study = useLastResult(job.phase === 'done' ? job.result : undefined)
  const running = job.phase === 'running'

  const i = Math.round((start[0] + Math.PI) / STEP)
  const j = GRID_OMEGA.indexOf(Math.round(start[1]))
  const clone = study?.grid[j * GRID_THETA.length + i]
  const expert = useMemo(() => rollout(expertPolicy, [start[0], start[1]] as PendulumState), [start])

  // One frame a step of 0.05 s: the states at steps 0..HORIZON.
  const playback = usePlayback(HORIZON + 1, { fps: 60 })
  const { pause, seek } = playback
  // A new start or a new clone opens at step 0.
  useEffect(() => {
    pause()
    seek(0)
  }, [expert, clone, pause, seek])
  const now = playback.frame

  const buildPhase = useCallback(
    (fig: Figure) => {
      const e = phasePath(expert.theta, expert.omega)
      const c = clone ? phasePath(clone.theta, clone.omega) : { x: [], y: [] }
      const eNow = phasePath(expert.theta.slice(0, now + 1), expert.omega.slice(0, now + 1))
      const cNow = clone ? phasePath(clone.theta.slice(0, now + 1), clone.omega.slice(0, now + 1)) : { x: [], y: [] }
      const head = (p: { theta: number[]; omega: number[] }) => {
        const k = Math.min(now, p.theta.length - 1)
        return { x: [p.theta[k] ?? 0], y: [p.omega[k] ?? 0] }
      }
      const ok = study ? study.gridUp.flatMap((u, k) => (u === 1 ? [k] : [])) : []
      const bad = study ? study.gridUp.flatMap((u, k) => (u === 0 ? [k] : [])) : []
      const gx = (k: number) => GRID_THETA[k % GRID_THETA.length]
      const gy = (k: number) => GRID_OMEGA[Math.floor(k / GRID_THETA.length)]
      return cartesian(
        [
          ...(study && study.round.theta.length > 0
            ? [
                points([
                  {
                    name: 'demonstration states',
                    x: study.round.theta,
                    y: study.round.omega,
                    colour: t.muted,
                    size: 3,
                    opacity: 0.5,
                    outline: false,
                  },
                ]),
              ]
            : []),
          ...(ok.length > 0
            ? [points([{ name: 'clone balances', x: ok.map(gx), y: ok.map(gy), colour: t.tab2, size: 6 }])]
            : []),
          ...(bad.length > 0
            ? [points([{ name: 'clone fails', x: bad.map(gx), y: bad.map(gy), colour: t.tab7, size: 6 }])]
            : []),
          lines([
            { name: 'expert, whole episode', ...e, colour: t.tab0, width: 1, opacity: 0.25 },
            { name: 'clone, whole episode', ...c, colour: t.tab1, width: 1, opacity: 0.25 },
            { name: 'expert', ...eNow, colour: t.tab0, width: 2 },
            { name: 'clone', ...cNow, colour: t.tab1, width: 2 },
          ]),
          points([
            { name: 'expert now', ...head(expert), colour: t.tab0, symbol: 'diamond', size: 9 },
            ...(clone ? [{ name: 'clone now', ...head(clone), colour: t.tab1, symbol: 'diamond', size: 9 }] : []),
          ]),
        ],
        {
          figure: fig,
          x: { label: 'angle $\\theta$ (rad, 0 upright)', limits: [-Math.PI, Math.PI] },
          y: { label: 'angular velocity $\\omega$ (rad/s)', limits: [-8, 8] },
        },
      )
    },
    [study, clone, expert, now, t],
  )

  const buildCost = useCallback(
    (fig: Figure) =>
      cartesian(
        study
          ? [
              lines([
                { name: 'expert', x: SECONDS, y: study.expertCost, colour: t.tab0 },
                { name: 'clone', x: SECONDS, y: study.cloneCost, colour: t.tab1 },
              ]),
            ]
          : [],
        {
          figure: fig,
          x: { label: 'horizon (s)', limits: [0, HORIZON * 0.05] },
          y: { label: 'mean cumulative cost' },
        },
      ),
    [study, t],
  )

  const total = (p?: { cost: number[] }) => (p ? p.cost.reduce((a, b) => a + b, 0) : undefined)
  return (
    <FigureFrame
      width="fill"
      height="auto"
      playback={playback}
      title="Behavioural cloning of a pendulum swing-up"
      caption={`Left: the phase plane of Pendulum-v1 (angle and angular velocity). Grey dots are the states of the expert's demonstrations; each labels one state with the expert's torque. An MLP with 64 ReLU units is fitted to these labels by Adam on squared error, then run on its own. Drag the start (the amber dot on the grid of starts): the blue path is the expert's episode and the orange path the clone's, over ${HORIZON} steps of 0.05 s; play to watch both pendulum states (diamonds) travel their paths, with the whole episodes faint. Green grid starts end balanced under the clone, red ones do not. Right: the mean cumulative cost over ${TESTS} test starts drawn as Pendulum-v1 draws its starts. The clone follows the expert for about a second, then leaves the states it was trained on and the gap keeps growing.`}
      controls={
        <>
          <NumberField
            label="expert episodes"
            value={demos}
            onChange={(v) => set({ demos: v })}
            min={1}
            max={64}
            step={1}
            integer
            ladder={[2, 4, 8, 16, 32]}
          />
          <NumberField
            label="training steps"
            value={steps}
            onChange={(v) => set({ steps: v })}
            min={50}
            max={3000}
            step={50}
            integer
            ladder={[100, 300, 1000, 2000]}
          />
          <NumberField
            label="learning rate"
            value={rate}
            onChange={(v) => set({ rate: v })}
            min={0.0005}
            max={0.05}
            step={0.0005}
            ladder={[0.003, 0.01, 0.03]}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={99} step={1} integer />
          <div className="w-full">
            <Player controller={playback} stamp={(f) => `$t$ = ${(f * 0.05).toFixed(2)} s`} />
          </div>
          <span className="text-xs text-muted-foreground">
            {running ? `training: ${Math.round(job.progress * 100)}%` : ''}
          </span>
        </>
      }
      readouts={[
        { label: 'labelled states', value: study ? String(study.round.labels) : '–' },
        { label: 'training error (MSE)', value: study ? formatNumber(study.round.mse) : '–' },
        {
          label: 'episode cost, expert / clone',
          value: study ? `${formatNumber(study.expertCost[HORIZON - 1])} / ${formatNumber(study.round.cost)}` : '–',
        },
        {
          label: 'test starts balanced, expert / clone',
          value: study ? `${Math.round(study.expertUpright * 100)}% / ${Math.round(study.round.upright * 100)}%` : '–',
        },
        {
          label: 'this start, expert / clone cost',
          value: `${formatNumber(total(expert) ?? 0)} / ${clone ? formatNumber(total(clone) ?? 0) : '–'}`,
        },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-[3fr_2fr]" style={{ opacity: running ? 0.6 : 1 }}>
        <div className="min-w-0" role="img" aria-label="Phase plane with expert and cloned trajectories">
          <ResponsiveChart
            aspect={1.35}
            build={buildPhase}
            overlay={
              <DraggablePoints
                points={[start]}
                labels={['start state']}
                colour={() => t.tab3}
                constrain={chain(onGrid(STEP, 1), inBox([-Math.PI, Math.PI], [-3, 3]))}
                onChange={(pts) => {
                  const p = pts[0]
                  if (p) setStart([p[0], p[1]])
                }}
              />
            }
          />
        </div>
        <ResponsiveChart className="min-w-0" aspect={1} build={buildCost} />
      </div>
    </FigureFrame>
  )
}
