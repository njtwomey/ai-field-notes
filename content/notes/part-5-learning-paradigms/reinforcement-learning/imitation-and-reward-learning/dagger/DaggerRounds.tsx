import { useCallback, useEffect, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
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
import { useLastResult } from '../_shared/figure'
import type { DaggerInput, DaggerStudy } from '../_shared/pendulum-imitation.stage'

type Shown = 'dagger' | 'bc'
const SHOWN: { value: Shown; label: string }[] = [
  { value: 'dagger', label: 'DAgger' },
  { value: 'bc', label: 'behavioural cloning' },
]
const TESTS = 20

/**
 * Behavioural cloning and DAgger on the pendulum swing-up, round by round, with the same network, training steps and
 * number of labels (`pendulum-imitation.stage.ts`). Left: each round's learner's mean episode cost on fixed test
 * starts. Right: the states labelled so far; the chosen round's states are coloured.
 */
export function DaggerRounds() {
  const t = useTokens()
  const { values, set } = useParams({
    rounds: 8,
    episodes: 2,
    steps: 300,
    rate: 0.01,
    seed: 1,
    shown: 'dagger' as Shown,
  })
  const { rounds, episodes, steps, rate, seed, shown } = values
  const stages = useMemo(
    () => [
      contentStage<undefined, DaggerStudy>({
        name: 'running both learners',
        module: 'imitation-and-reward-learning/_shared/pendulum-imitation',
        fn: 'daggerStudy',
        input: (): DaggerInput => ({
          iterations: rounds,
          episodes,
          steps,
          learningRate: rate,
          hidden: 64,
          seed,
          tests: TESTS,
        }),
      }),
    ],
    [rounds, episodes, steps, rate, seed],
  )
  const job = useJob<DaggerStudy>({ stages, inputs: [stages] })
  const study = useLastResult(job.phase === 'done' ? job.result : undefined)
  const running = job.phase === 'running'
  const n = study?.dagger.length ?? 1

  const walk = usePlayback(n, { fps: 60 })
  const { pause, seek } = walk
  useEffect(() => {
    pause()
    seek(0)
  }, [study, pause, seek])
  const k = Math.min(walk.frame, n - 1)
  const runOf = study ? (shown === 'bc' ? study.bc : study.dagger) : []
  const colour = shown === 'bc' ? t.tab1 : t.tab2

  const buildCost = useCallback(
    (fig: Figure) => {
      const xs = study ? study.dagger.map((_, i) => i + 1) : []
      return cartesian(
        study
          ? [
              lines([
                { name: 'behavioural cloning', x: xs, y: study.bc.map((r) => r.cost), colour: t.tab1, markers: true },
                { name: 'DAgger', x: xs, y: study.dagger.map((r) => r.cost), colour: t.tab2, markers: true },
                {
                  name: 'expert',
                  x: [1, Math.max(2, n)],
                  y: [study.expertCost, study.expertCost],
                  colour: t.tab0,
                  dash: 'dashed',
                },
              ]),
            ]
          : [],
        {
          figure: fig,
          x: { label: 'round', limits: [1, Math.max(2, n)] },
          y: { label: 'mean episode cost', scale: 'log', limits: [50, 3000] },
        },
      )
    },
    [study, n, t],
  )

  const buildStates = useCallback(
    (fig: Figure) => {
      const before = runOf.slice(0, k)
      const now = runOf[k]
      const bx = before.flatMap((r) => r.theta)
      const by = before.flatMap((r) => r.omega)
      return cartesian(
        [
          ...(bx.length > 0
            ? [
                points([
                  { name: 'earlier rounds', x: bx, y: by, colour: t.muted, size: 3, opacity: 0.5, outline: false },
                ]),
              ]
            : []),
          ...(now && now.theta.length > 0
            ? [points([{ name: `round ${k + 1}`, x: now.theta, y: now.omega, colour, size: 3, outline: false }])]
            : []),
        ],
        {
          figure: fig,
          x: { label: 'angle $\\theta$ (rad, 0 upright)', limits: [-Math.PI, Math.PI] },
          y: { label: 'angular velocity $\\omega$ (rad/s)', limits: [-8, 8] },
        },
      )
    },
    [runOf, k, colour, t],
  )

  const now = study ? { bc: study.bc[k], dagger: study.dagger[k] } : undefined
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="DAgger against behavioural cloning on the pendulum swing-up"
      caption={`Both learners train the same MLP (64 ReLU units, Adam on squared error) on states labelled with the swing-up expert's torque, and both receive the same number of labels each round. Behavioural cloning labels states of new expert episodes. DAgger's first round is the same; from the second round on it runs its current learner and has the expert label the states the learner reaches. Left: each round's learner run on its own from ${TESTS} fixed test starts (log scale; the dashed line is the expert). Right: the labelled states, the chosen round in colour and earlier rounds in grey. Step through the rounds with the player or drag the vertical line.`}
      controls={
        <>
          <NumberField
            label="rounds"
            value={rounds}
            onChange={(v) => set({ rounds: v })}
            min={2}
            max={20}
            step={1}
            integer
            ladder={[4, 8, 12]}
          />
          <NumberField
            label="episodes per round"
            value={episodes}
            onChange={(v) => set({ episodes: v })}
            min={1}
            max={8}
            step={1}
            integer
            ladder={[1, 2, 4]}
          />
          <NumberField
            label="training steps per round"
            value={steps}
            onChange={(v) => set({ steps: v })}
            min={50}
            max={2000}
            step={50}
            integer
            ladder={[100, 300, 1000]}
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
          <Choice label="states of" value={shown} options={SHOWN} onChange={(v) => set({ shown: v })} />
          <span className="text-xs text-muted-foreground">
            {running ? `training: ${Math.round(job.progress * 100)}%` : ''}
          </span>
          <div className="w-full">
            <Player controller={walk} stamp={(i) => `round ${i + 1}`} />
          </div>
        </>
      }
      readouts={[
        { label: 'round', value: String(k + 1) },
        { label: 'labels', value: now ? String(now.dagger.labels) : '–' },
        {
          label: 'episode cost, cloning / DAgger',
          value: now ? `${formatNumber(now.bc.cost)} / ${formatNumber(now.dagger.cost)}` : '–',
        },
        {
          label: 'test starts balanced, cloning / DAgger',
          value: now ? `${Math.round(now.bc.upright * 100)}% / ${Math.round(now.dagger.upright * 100)}%` : '–',
        },
        {
          label: 'training error, cloning / DAgger',
          value: now ? `${formatNumber(now.bc.mse)} / ${formatNumber(now.dagger.mse)}` : '–',
        },
        { label: 'expert episode cost', value: study ? formatNumber(study.expertCost) : '–' },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2" style={{ opacity: running ? 0.6 : 1 }}>
        <ResponsiveChart
          className="min-w-0"
          aspect={1.15}
          build={buildCost}
          overlay={
            <DraggableLine
              colour={t.tab3}
              axis="x"
              value={k + 1}
              onChange={(x) => seek(Math.max(0, Math.min(n - 1, Math.round(x) - 1)))}
              min={1}
              max={Math.max(2, n)}
              step={1}
              label="round"
            />
          }
        />
        <ResponsiveChart className="min-w-0" aspect={1.15} build={buildStates} />
      </div>
    </FigureFrame>
  )
}
