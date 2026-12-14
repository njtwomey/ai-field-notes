import { useCallback, useEffect, useMemo } from 'react'
import type { Paint } from 'omai-engine/scene'
import { fromAscii } from 'omai-engine/worlds'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { worldView } from 'omai-render/gym'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  SceneView,
  SeedInput,
  useParams,
  usePlayback,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { FEEDBACK_CELLS, FEEDBACK_MAP, feedbackStudy, type Learner, LEARNERS } from '../_shared/feedback-study'

const WORLD = fromAscii(FEEDBACK_MAP)

/** Flattened [N, E, S, W] arrows, four per cell, as the rows worldView draws. */
const rows = (flat: readonly number[]) => Array.from({ length: FEEDBACK_CELLS }, (_, c) => flat.slice(4 * c, 4 * c + 4))

const NAMES: Record<Learner, string> = {
  supervised: 'supervised: told the best action',
  bandit: 'bandit: reward of this step only',
  rl: 'reinforcement: reward and next state',
}
const TONES: Record<Learner, Paint> = { supervised: 'tab2', bandit: 'tab1', rl: 'tab0' }

/**
 * Three kinds of feedback on one stream of random experience in a 5 by 5 grid world: the share of cells whose greedy
 * action is optimal for a supervised learner, a bandit learner and a reinforcement learner, and their greedy arrows at a
 * chosen point of the stream.
 */
export function FeedbackKinds() {
  const t = useTokens()
  const { values, set } = useParams({ steps: 3000, alpha: 0.5, gamma: 0.95, seed: 1 })
  const { steps, alpha, gamma, seed } = values
  const result = useMemo(() => feedbackStudy({ steps, alpha, gamma, seed }), [steps, alpha, gamma, seed])
  const last = result.t[result.t.length - 1] ?? 0
  // Two frames a checkpoint (about 120 checkpoints), so the stream plays in about four seconds.
  const frames = Math.max(1, 2 * (result.t.length - 1) + 1)
  const playback = usePlayback(frames, { fps: 60 })
  const { pause, seek } = playback
  // A new stream opens at its start.
  useEffect(() => {
    pause()
    seek(0)
  }, [result, pause, seek])
  const index = Math.min(Math.floor(playback.frame / 2), result.t.length - 1)
  const shown = result.t[index] ?? 0

  const scenes = useMemo(
    () => LEARNERS.map((learner) => worldView(WORLD, { policy: rows(result.arrows[learner][index] ?? []) })),
    [result, index],
  )

  const build = useCallback(
    (fig: Figure) => {
      const colour: Record<Learner, string> = { supervised: t.tab2, bandit: t.tab1, rl: t.tab0 }
      return cartesian(
        [
          lines(
            LEARNERS.map((learner) => ({
              name: NAMES[learner],
              x: result.t,
              y: result.solved[learner],
              colour: colour[learner],
              width: 2,
            })),
          ),
        ],
        {
          figure: fig,
          x: { label: 'transitions of random experience', limits: [0, last] },
          y: { label: 'cells with an optimal greedy action (%)', limits: [0, 100] },
        },
      )
    },
    [result, last, t],
  )

  const at = (learner: Learner) => `${formatNumber(result.solved[learner][index] ?? 0)}%`

  return (
    <FigureFrame
      width="fill"
      height="auto"
      playback={playback}
      title="Three kinds of feedback on the same experience"
      caption="A 5 by 5 grid world: start S bottom left, goal G top right, a wall across the second row and one block below it, reward 1 on reaching the goal and 0 for every other step. A random walk generates one stream of transitions, restarting from S at the goal or after 200 steps. Three learners read the same stream. The supervised learner is told the optimal action in each state it visits and keeps the most frequent label. The bandit learner is Q-learning with discount 0: it learns only from the reward of each step. The reinforcement learner is Q-learning with discount $\gamma$: it also bootstraps from the value of the next state. Top: the share of the 20 open cells (goal excluded) whose unique greedy action is optimal. Bottom: each learner's greedy arrows at the chosen point; a cell without an arrow has no label yet or tied action values. Play to watch the arrows fill in as the stream goes on, or drag the amber vertical line to choose the point. Set $\gamma$ to 0 to turn the reinforcement learner into the bandit learner."
      controls={
        <>
          <NumberField
            label="transitions"
            value={steps}
            onChange={(v) => set({ steps: v })}
            min={100}
            max={10000}
            step={100}
            integer
            ladder={[1000, 3000, 10000]}
          />
          <NumberField
            label="step size $\alpha$"
            value={alpha}
            onChange={(v) => set({ alpha: v })}
            min={0.01}
            max={1}
            step={0.05}
            ladder={[0.1, 0.5, 1]}
          />
          <NumberField
            label="discount $\gamma$ (reinforcement learner)"
            value={gamma}
            onChange={(v) => set({ gamma: v })}
            min={0}
            max={0.99}
            step={0.05}
            ladder={[0, 0.5, 0.95]}
          />
          <SeedInput value={seed} onChange={(v) => set({ seed: v })} />
          <div className="w-full">
            <Player
              controller={playback}
              stamp={(f) => `${result.t[Math.min(Math.floor(f / 2), result.t.length - 1)] ?? 0} transitions`}
            />
          </div>
        </>
      }
      readouts={[
        { label: 'transitions shown', value: String(result.t[index] ?? 0) },
        { label: 'goal reached so far', value: `${result.goals[index] ?? 0} times` },
        {
          label: 'optimal cells (supervised / bandit / reinforcement)',
          value: `${at('supervised')} / ${at('bandit')} / ${at('rl')}`,
        },
      ]}
    >
      <div className="flex flex-col gap-3">
        <ResponsiveChart
          aspect={720 / 280}
          narrowAspect={1.4}
          build={build}
          overlay={
            <DraggableLine
              colour={t.tab3}
              axis="x"
              value={shown}
              onChange={(x) => {
                pause()
                const i = result.t.findIndex((v) => v >= x)
                seek(2 * (i < 0 ? result.t.length - 1 : i))
              }}
              min={0}
              max={last}
              step={1}
              label="point of the stream shown in the grids"
            />
          }
        />
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
          {LEARNERS.map((learner, i) => (
            <figure key={learner} className="flex flex-col gap-1">
              <figcaption className="text-sm text-muted-foreground">{NAMES[learner]}</figcaption>
              <div role="img" aria-label={`Grid world with the greedy arrows of the ${learner} learner`}>
                <SceneView
                  scene={scenes[i]!}
                  tones={{ policy: TONES[learner] }}
                  className="mx-auto h-auto w-full max-w-xs"
                />
              </div>
            </figure>
          ))}
        </div>
      </div>
    </FigureFrame>
  )
}
