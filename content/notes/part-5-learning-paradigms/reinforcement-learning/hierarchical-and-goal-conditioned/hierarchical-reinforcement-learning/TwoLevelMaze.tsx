import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useJob, useParams, useTokens, Choice } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import { blockMeans, useLastResult } from '../_shared/figure'
import { gridAxes, gridLayers } from '../_shared/grid-draw'
import {
  EPSILON,
  GAMMA,
  GOAL,
  type LowLevel,
  MAX_STEPS,
  MAZE,
  SHORTEST,
  START,
  SUBGOALS,
  type TwoLevelInput,
  type TwoLevelStudy,
} from '../_shared/two-level'

const BLOCK = 5
const SHOWN: { value: LowLevel; label: string }[] = [
  { value: 'pretrained', label: 'pretrained skills' },
  { value: 'learnt', label: 'skills learnt alongside' },
]

/**
 * A two-level agent (high level picks a subgoal every k steps, low level drives to it) against flat Q-learning on a
 * nine-room maze (`../_shared/two-level`, in the stage worker): steps per episode, and the greedy rollout with its
 * subgoals after training.
 */
export function TwoLevelMaze() {
  const t = useTokens()
  const { values, set } = useParams({
    horizon: 10,
    episodes: 150,
    runs: 3,
    seed: 1,
    shown: 'pretrained' as LowLevel,
  })
  const { horizon, episodes, runs, seed, shown } = values
  const stages = useMemo(
    () => [
      contentStage<undefined, TwoLevelStudy>({
        name: 'training',
        module: 'hierarchical-and-goal-conditioned/_shared/two-level',
        fn: 'twoLevelStudy',
        input: (): TwoLevelInput => ({ horizon, episodes, runs, seed }),
      }),
    ],
    [horizon, episodes, runs, seed],
  )
  const job = useJob<TwoLevelStudy>({ stages, inputs: [stages] })
  const study = useLastResult(job.phase === 'done' ? job.result : undefined)
  const running = job.phase === 'running'

  const buildCurves = useCallback(
    (fig: Figure) => {
      const axes = {
        figure: fig,
        x: { label: 'training episode', limits: [1, Math.max(2, episodes)] as [number, number] },
        y: { label: 'steps per episode', limits: [0, MAX_STEPS] as [number, number] },
      }
      if (!study) return cartesian([], axes)
      const curve = (v: readonly number[]) => {
        const y = blockMeans(v, BLOCK)
        return { x: y.map((_, i) => i * BLOCK + (BLOCK + 1) / 2), y }
      }
      return cartesian(
        [
          lines([
            { name: 'flat Q-learning', ...curve(study.flat), colour: t.tab0 },
            { name: 'two levels, pretrained skills', ...curve(study.pretrained), colour: t.tab1 },
            { name: 'two levels, skills learnt alongside', ...curve(study.learnt), colour: t.tab2 },
            {
              name: `shortest route (${SHORTEST})`,
              x: [1, Math.max(2, episodes)],
              y: [SHORTEST, SHORTEST],
              colour: t.muted,
              dash: 'dashed',
            },
          ]),
        ],
        axes,
      )
    },
    [study, episodes, t],
  )

  const rollout = study?.rollout[shown]
  const buildMap = useCallback(
    (fig: Figure) =>
      cartesian(
        gridLayers(t, MAZE, {
          dots: { name: 'candidate subgoals', cells: SUBGOALS },
          ...(rollout
            ? {
                paths: [
                  { name: 'greedy rollout', cells: rollout.path, colour: shown === 'pretrained' ? t.tab1 : t.tab2 },
                ],
                diamonds: { name: 'subgoals chosen', cells: rollout.subgoals },
              }
            : {}),
          marks: [
            { cell: START, text: 'S' },
            { cell: GOAL, text: 'G' },
          ],
        }),
        { figure: fig, ...gridAxes(MAZE) },
      ),
    [rollout, shown, t],
  )

  const last = (v: readonly number[] | undefined) =>
    v && v.length > 0 ? formatNumber(v.slice(-10).reduce((a, b) => a + b, 0) / Math.min(10, v.length)) : '–'

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A subgoal hierarchy on a nine-room maze"
      caption={`Every episode starts at S; reaching G pays 1 and ends it, every other move pays 0, and an episode is cut off after ${MAX_STEPS} steps ($\\gamma = ${GAMMA}$, $\\varepsilon$-greedy with $\\varepsilon = ${EPSILON}$ at both levels). The high level chooses a subgoal (grey dots: the doorways, the room centres and G) and learns its values by SMDP Q-learning; it chooses again after $k$ steps or when the subgoal is reached. Pretrained skills drive to any subgoal along a shortest route; learnt skills are a goal-conditioned Q-table trained at the same time on the reward −1 per step until the subgoal, with every move updating every subgoal's row. Left: steps per training episode, averaged over ${runs} runs and over blocks of ${BLOCK} episodes. Right: the greedy rollout from S after the first run's training, with the subgoals it chose (diamonds). Flat Q-learning almost never reaches G within the cut-off, so it has no reward to learn from. With $k = 1$ the high level chooses every step; with pretrained skills it is then a flat learner over twenty actions and fails like one, while learnt skills still explore, because their values start optimistic.`}
      controls={
        <>
          <NumberField
            label="subgoal horizon $k$"
            value={horizon}
            onChange={(v) => set({ horizon: v })}
            min={1}
            max={40}
            step={1}
            integer
            ladder={[1, 3, 5, 10, 20]}
          />
          <NumberField
            label="episodes"
            value={episodes}
            onChange={(v) => set({ episodes: v })}
            min={20}
            max={500}
            step={10}
            integer
            ladder={[50, 150, 300]}
          />
          <NumberField
            label="runs"
            value={runs}
            onChange={(v) => set({ runs: v })}
            min={1}
            max={10}
            step={1}
            integer
            ladder={[1, 3, 5]}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={99} step={1} integer />
          <Choice label="rollout shows" value={shown} options={SHOWN} onChange={(v) => set({ shown: v })} />
          <span className="text-xs text-muted-foreground">
            {running ? `training: ${Math.round(job.progress * 100)}%` : ''}
          </span>
        </>
      }
      readouts={[
        {
          label: 'steps in the last 10 episodes: flat / pretrained / learnt',
          value: study ? [study.flat, study.pretrained, study.learnt].map(last).join(' / ') : '–',
        },
        {
          label: 'greedy rollout: steps, subgoals chosen',
          value: rollout
            ? `${rollout.path.length - 1}${rollout.path[rollout.path.length - 1] === GOAL ? '' : ' (no goal)'}, ${rollout.subgoals.length}`
            : '–',
        },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-[3fr_2fr]" style={{ opacity: running ? 0.6 : 1 }}>
        <ResponsiveChart className="min-w-0" aspect={1.4} build={buildCurves} />
        <ResponsiveChart className="min-w-0" square build={buildMap} />
      </div>
    </FigureFrame>
  )
}
