import { useCallback, useEffect, useMemo } from 'react'
import { cartesian, lines, points, vectorField } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, Player, ResponsiveChart, useParams, usePlayback, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { gridEpisodes } from '../_shared/episodes'
import { gridAxes, gridLayers } from '../_shared/grid-chart'
import { gridTask } from '../_shared/grid-model'

/** The 4 × 3 world of Russell and Norvig: a wall, the +1 goal top right, the −1 trap below it, the start bottom left. */
const ROWS = ['...G', '.#.T', 'S...']
const ACTION_NAMES = ['up', 'right', 'down', 'left']
const MOVES: readonly (readonly [number, number])[] = [
  [0, 1],
  [1, 0],
  [0, -1],
  [-1, 0],
]
const MAX_STEPS = 60
/** The colour range of the value table (the optimal values lie in about [−0.6, 0.95]). */
const RANGE: [number, number] = [-1, 1]

/**
 * The agent–environment loop on a small gridworld: an ε-greedy agent observes its cell, picks a move, the world moves
 * it (sideways with the noise probability) and pays a reward. One episode is stepped through with the player; the
 * other episodes show how the discounted return varies around the policy's value.
 */
export function AgentLoop() {
  const t = useTokens()
  const { values: fig, set } = useParams({ epsilon: 0.1, noise: 0.2, gamma: 0.95, step: -0.04, episodes: 30, seed: 1 })
  const { epsilon, noise, gamma, step, episodes: count, seed } = fig

  const task = useMemo(
    () => gridTask(ROWS, { slip: noise, gamma, stepReward: step, goalReward: 1, trapReward: -1, hazard: 'end' }),
    [noise, gamma, step],
  )
  const run = useMemo(
    () => gridEpisodes(task.model, task.width, task.start, { epsilon, episodes: count, seed, maxSteps: MAX_STEPS }),
    [task, epsilon, count, seed],
  )
  const episode = run.episodes[0]
  const n = episode.steps.length

  const walk = usePlayback(n + 1, { fps: 60 })
  const { pause, seek } = walk
  useEffect(() => {
    pause()
    seek(0)
  }, [episode, pause, seek])
  const k = Math.min(walk.frame, n)
  const here = k < n ? episode.steps[k].state : (episode.steps[n - 1]?.next ?? task.start)
  // The cells visited so far, without the repeats of blocked moves.
  const route = useMemo(() => {
    const cells = [task.start, ...episode.steps.slice(0, k).map((s) => s.next)]
    return cells.filter((s, i) => i === 0 || s !== cells[i - 1])
  }, [task, episode, k])
  const finals = run.episodes.map((e) => e.returns[e.returns.length - 1])
  const meanReturn = finals.reduce((a, b) => a + b, 0) / finals.length
  const value = run.values[task.start]

  const buildGrid = useCallback(
    (fg: Figure) => {
      const [x, y] = [here % task.width, Math.floor(here / task.width)]
      const next = k < n ? episode.steps[k] : undefined
      return cartesian(
        [
          ...gridLayers(t, {
            width: task.width,
            height: task.height,
            kinds: task.kinds,
            values: run.values,
            range: RANGE,
            label: '$v_\\pi$',
            route,
          }),
          ...(next
            ? [
                vectorField(
                  [
                    {
                      from: [x, y] as [number, number],
                      to: [x + 0.42 * MOVES[next.action][0], y + 0.42 * MOVES[next.action][1]] as [number, number],
                      magnitude: 1,
                    },
                  ],
                  { colour: t.fg, head: 8, width: 2.4 },
                ),
              ]
            : []),
          points([{ name: 'agent', x: [x], y: [y], colour: t.fg, symbol: 'diamond', size: 16 }]),
        ],
        { figure: fg, ...gridAxes(task.width, task.height) },
      )
    },
    [task, run, here, route, k, n, episode, t],
  )

  const buildReturns = useCallback(
    (fg: Figure) => {
      const others = run.episodes.slice(1)
      const played = episode.returns.slice(0, k + 1)
      const longest = Math.max(...run.episodes.map((e) => e.returns.length - 1), 1)
      return cartesian(
        [
          lines([
            ...others.map((e) => ({
              name: 'other episodes',
              x: e.returns.map((_, i) => i),
              y: [...e.returns],
              colour: t.tab0,
              width: 1,
              opacity: 0.35,
            })),
            {
              name: '$v_\\pi$(start)',
              x: [0, longest],
              y: [value, value],
              colour: t.fg,
              width: 1.5,
              dash: 'dashed' as const,
            },
            { name: 'this episode', x: played.map((_, i) => i), y: played, colour: t.tab1, width: 2.5 },
          ]),
          points([{ name: 'now', x: [k], y: [played[k]], colour: t.fg, symbol: 'diamond', size: 12 }]),
        ],
        {
          figure: fg,
          x: { label: 'step $t$', limits: [0, longest] },
          y: { label: 'discounted return so far' },
        },
      )
    },
    [run, episode, k, value, t],
  )

  const current = k < n ? episode.steps[k] : undefined
  const previous = k > 0 ? episode.steps[k - 1] : undefined
  const cell = (s: number) => `(${s % task.width}, ${Math.floor(s / task.width)})`

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The agent–environment loop"
      caption={
        'Left: the 4 × 3 gridworld of Russell and Norvig. At each step the agent (diamond) observes its cell $S_t$ and chooses a move $A_t$ (black arrow): the best move under the optimal action values, or a uniformly random one with probability $\\varepsilon$. The world moves it ahead, or sideways with the noise probability, or not at all when a wall or the edge is in the way, and pays the reward $R_{t+1}$: +1 for entering the goal G, −1 for the trap T (both end the episode) and the step reward otherwise. The orange arrows trace the cells visited. Colour is $v_\\pi$, the expected discounted return from each cell under this policy. Right: the discounted return collected so far, for the episode on the left (orange) and for other episodes with the same policy (blue). The final returns scatter around $v_\\pi$(start) (dashed). Step through the episode with the player; change the seed for another one.'
      }
      controls={
        <>
          <NumberField
            label="exploration $\varepsilon$"
            value={epsilon}
            onChange={(v) => set({ epsilon: v })}
            min={0}
            max={1}
            step={0.05}
          />
          <NumberField
            label="noise (sideways probability)"
            value={noise}
            onChange={(v) => set({ noise: v })}
            min={0}
            max={0.6}
            step={0.02}
          />
          <NumberField
            label="discount $\gamma$"
            value={gamma}
            onChange={(v) => set({ gamma: v })}
            min={0.5}
            max={0.99}
            step={0.01}
          />
          <NumberField
            label="step reward"
            value={step}
            onChange={(v) => set({ step: v })}
            min={-0.3}
            max={0}
            step={0.01}
          />
          <NumberField
            label="episodes"
            value={count}
            onChange={(v) => set({ episodes: v })}
            min={1}
            max={200}
            step={1}
            integer
            ladder={[1, 10, 30, 100, 200]}
          />
          <NumberField
            label="seed"
            value={seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={999}
            step={1}
            integer
          />
          <div className="w-full">
            <Player controller={walk} stamp={(i) => `t = ${i}`} />
          </div>
        </>
      }
      readouts={[
        { label: 'state $S_t$', value: cell(here) },
        { label: 'action $A_t$', value: current ? ACTION_NAMES[current.action] : 'episode over' },
        { label: 'last move', value: previous ? previous.outcome : '–' },
        { label: 'last reward $R_t$', value: previous ? formatNumber(previous.reward) : '–' },
        { label: 'return so far', value: formatNumber(episode.returns[k]) },
        { label: '$v_\\pi$(start)', value: formatNumber(value) },
        { label: `mean final return (${count})`, value: formatNumber(meanReturn) },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-[3fr_2fr]">
        <div
          className="min-w-0"
          role="img"
          aria-label="A gridworld with the agent, its route and the values of its policy"
        >
          <ResponsiveChart aspect={(task.width + 1.6) / task.height} build={buildGrid} />
        </div>
        <ResponsiveChart
          className="min-w-0"
          aspect={288 / 300}
          narrowAspect={1.4}
          narrowBelow={200}
          build={buildReturns}
        />
      </div>
    </FigureFrame>
  )
}
