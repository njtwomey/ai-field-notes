import { useCallback, useMemo } from 'react'
import { fromAscii } from 'omai-engine/worlds'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { worldView } from 'omai-render/gym'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  SceneView,
  SeedInput,
  useJob,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import type { DynaMazeInput, DynaMazeResult } from '../_shared/dyna.stage'
import { arrowRows, useLastResult } from '../_shared/figure-hooks'
import { DYNA_CELLS, DYNA_MAZE, DYNA_SHORTEST } from '../_shared/mazes'

const WORLD = fromAscii(DYNA_MAZE)

const mean = (xs: readonly number[]) => (xs.length === 0 ? Number.NaN : xs.reduce((a, b) => a + b, 0) / xs.length)

/**
 * Dyna-Q against Q-learning on Sutton and Barto's Dyna maze: steps per episode averaged over runs, and the greedy
 * arrows of the first run after a chosen episode, where values have reached.
 */
export function DynaMaze() {
  const t = useTokens()
  const { values, set } = useParams({ n: 50, episodes: 50, runs: 5, seed: 1, episode: 2 })
  const { n, episodes, runs, seed } = values
  const job = useJob<DynaMazeResult>({
    inputs: [n, episodes, runs, seed],
    stages: [
      contentStage<undefined, DynaMazeResult>({
        name: 'training both agents',
        module: 'model-based-and-offline/_shared/dyna',
        fn: 'dynaMazeStudy',
        input: (): DynaMazeInput => ({ n, episodes, runs, seed, alpha: 0.1, epsilon: 0.1 }),
      }),
    ],
  })
  const result = useLastResult(job.phase === 'done' ? job.result : undefined)
  const total = result?.input.episodes ?? episodes
  const episode = Math.min(values.episode, total)
  const axis = useMemo(() => Array.from({ length: total }, (_, e) => e + 1), [total])

  const scenes = useMemo(
    () =>
      [result?.qArrows[episode], result?.dynaArrows[episode]].map((flat) =>
        worldView(WORLD, flat ? { policy: arrowRows(flat, DYNA_CELLS) } : {}),
      ),
    [result, episode],
  )
  const reached = [result?.qArrows[episode], result?.dynaArrows[episode]].map((flat) =>
    flat ? flat.reduce((a, b) => a + b, 0) : 0,
  )

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        result
          ? [
              lines([
                {
                  name: 'shortest path',
                  x: [1, total],
                  y: [DYNA_SHORTEST, DYNA_SHORTEST],
                  colour: t.muted,
                  dash: 'dashed',
                  width: 1.5,
                },
                { name: 'Q-learning ($n = 0$)', x: axis, y: result.qLearning, colour: t.tab0, width: 2 },
                { name: `Dyna-Q ($n = ${result.input.n}$)`, x: axis, y: result.dyna, colour: t.tab1, width: 2 },
              ]),
            ]
          : [],
        {
          figure: fig,
          title: `steps per episode, mean of ${result?.input.runs ?? runs} runs`,
          x: { label: 'episode', limits: [0, total] },
          y: { label: 'steps per episode', scale: 'log', limits: [10, 2000] },
        },
      ),
    [result, axis, total, runs, t],
  )

  const status =
    job.phase === 'running'
      ? `training… ${Math.round(100 * job.progress)}%`
      : job.phase === 'error'
        ? `failed: ${String(job.error)}`
        : 'ready'

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Dyna-Q on the Dyna maze"
      caption="The maze of Sutton and Barto (Figure 8.2): 6 by 9 cells, start S on the left, goal G top right, reward 1 on reaching the goal and 0 for every other step, discount 0.95. Both agents act $\varepsilon$-greedily with $\varepsilon = 0.1$ and step size $\alpha = 0.1$. Q-learning is Dyna-Q with $n = 0$. Dyna-Q makes $n$ extra Q-learning updates after every real step, on state-action pairs drawn at random from its model of the transitions seen so far. Top: steps per episode on a log scale. Bottom: the greedy action of the first run in every cell whose value is above 0, after the chosen episode. A cell without an arrow has a value that the goal's reward has not reached yet. Drag the green vertical line to choose the episode; episode 0 is before any learning."
      controls={
        <>
          <NumberField
            label="planning steps $n$"
            value={n}
            onChange={(v) => set({ n: v })}
            min={0}
            max={200}
            step={1}
            integer
            ladder={[5, 10, 50]}
          />
          <NumberField
            label="episodes"
            value={episodes}
            onChange={(v) => set({ episodes: v })}
            min={5}
            max={100}
            step={1}
            integer
            ladder={[20, 50, 100]}
          />
          <NumberField
            label="runs averaged"
            value={runs}
            onChange={(v) => set({ runs: v })}
            min={1}
            max={20}
            step={1}
            integer
            ladder={[1, 5, 10]}
          />
          <SeedInput value={seed} onChange={(v) => set({ seed: v })} />
        </>
      }
      readouts={[
        { label: 'status', value: status },
        { label: 'after episode', value: String(episode) },
        { label: 'cells with an arrow (Q-learning / Dyna-Q)', value: `${reached[0]} / ${reached[1]}` },
        {
          label: 'mean steps, last 10 episodes (Q-learning / Dyna-Q)',
          value: result
            ? `${formatNumber(mean(result.qLearning.slice(-10)))} / ${formatNumber(mean(result.dyna.slice(-10)))}`
            : '…',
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
              colour={t.tab2}
              axis="x"
              value={episode}
              onChange={(x) => set({ episode: Math.min(total, Math.max(0, Math.round(x))) })}
              min={0}
              max={total}
              step={1}
              label="episode shown in the mazes"
            />
          }
        />
        <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
          {['Q-learning (n = 0)', `Dyna-Q (n = ${result?.input.n ?? n})`].map((label, i) => (
            <figure key={label} className="flex flex-col gap-1">
              <figcaption className="text-sm text-muted-foreground">{`${label}: greedy arrows after episode ${episode}`}</figcaption>
              <div role="img" aria-label={`Dyna maze with the greedy arrows of ${label} after episode ${episode}`}>
                <SceneView
                  scene={scenes[i]!}
                  tones={{ policy: i === 0 ? 'tab0' : 'tab1' }}
                  className="mx-auto h-auto w-full max-w-md"
                />
              </div>
            </figure>
          ))}
        </div>
      </div>
    </FigureFrame>
  )
}
