import { useCallback, useEffect, useMemo, useState } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import { extentOf, type Figure, niceRange, padRange } from 'omai-render/figure'
import {
  Backdrop,
  ControlPanel,
  DraggableLine,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  Toggle,
  useJob,
  useOverlay,
  useParams,
  usePlayback,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { qFromV, valueIteration } from 'omai-engine/rl'
import { Button } from '@/components/ui/button'
import { contentStage } from '@/workers/stage'
import { gridAxes, gridLayers } from '../_shared/grid-chart'
import { type GridTask, routeOf } from '../_shared/grid-model'
import { greedyActions, omaiMdp, withTerminalValues } from '../_shared/planning'
import type { MazeMethod, MazeTraining, MazeTrainingInput } from './maze-training.stage'
import { MAZE_OPTIONS, mazeRows, mazeTask, presetWalls, wallsConnect, type MazeName } from './mazes'

const MAX_STEPS = 1000

const METHODS: { value: MazeMethod; label: string }[] = [
  { value: 'q-learning', label: 'Q-learning' },
  { value: 'sarsa', label: 'SARSA' },
]

/** The optimal values of the maze (omai value iteration on its model), and the greedy route from the start. */
function optimum(task: GridTask) {
  const mdp = omaiMdp(task.model)
  const { V: optimal } = valueIteration(mdp, { tol: 1e-10 })
  const V = withTerminalValues(task.model, optimal)
  const policy = greedyActions(task.model, qFromV(mdp, optimal))
  return { V, route: routeOf(task, policy) }
}

/** A click on the chart, in cells. */
function ClickCell({ onClick }: { onClick: (p: [number, number]) => void }) {
  const { dataOf } = useOverlay()
  return (
    <Backdrop
      cursor="pointer"
      onPointerDown={(e) => {
        const [x, y] = dataOf(e)
        onClick([x, y])
      }}
    />
  )
}

/**
 * A maze learnt by Q-learning or SARSA (omai `qLearning` and `sarsa` on the maze as an omai grid world), trained in
 * the site worker (`maze-training.stage.ts`): nothing trains until Train is pressed; then any episode can be picked on
 * the learning curve and played, over the values max_a Q(s, a) and the greedy policy the agent held after it.
 */
export function MazeExplorer() {
  const tokens = useTokens()
  const { values, set } = useParams({
    maze: 'routes' as MazeName,
    method: 'q-learning' as MazeMethod,
    gamma: 0.95,
    slip: 0,
    alpha: 0.5,
    epsilon: 0.1,
    decay: false as boolean,
    episodes: 300,
    seed: 1,
  })
  const { maze: name, method, gamma, slip, alpha, epsilon, decay, episodes, seed } = values

  // Clicked walls belong to their maze; another maze opens with its preset walls.
  const [layout, setLayout] = useState(() => ({ name, walls: presetWalls(name) }))
  const walls = layout.name === name ? layout.walls : presetWalls(name)
  const rows = useMemo(() => mazeRows(name, walls), [name, walls])
  const task = useMemo(() => mazeTask(rows, { gamma, slip }), [rows, gamma, slip])
  const best = useMemo(() => optimum(task), [task])

  const settings: MazeTrainingInput = useMemo(
    () => ({ rows, slip, gamma, method, alpha, epsilon, decay, episodes, seed, maxSteps: MAX_STEPS }),
    [rows, slip, gamma, method, alpha, epsilon, decay, episodes, seed],
  )
  const [trained, setTrained] = useState<{ input: MazeTrainingInput; task: GridTask } | null>(null)
  const stale = trained !== null && JSON.stringify(trained.input) !== JSON.stringify(settings)
  const stages = useMemo(
    () =>
      trained
        ? [
            contentStage<undefined, MazeTraining>({
              name: 'training',
              module: 'solving-a-maze/maze-training',
              fn: 'trainMaze',
              input: () => trained.input,
            }),
          ]
        : [],
    [trained],
  )
  // The grid shows the current layout; the learnt values belong to the trained one, so they are drawn while the two
  // have the same size.
  const shown = task
  const fits = trained !== null && trained.task.width === task.width && trained.task.height === task.height
  const job = useJob<MazeTraining>({ stages, inputs: [trained], active: trained !== null })
  const run = job.phase === 'done' && fits ? job.result : undefined

  // The chosen episode (the last by default) and the step of it being played.
  const [picked, setPicked] = useState<{ run: MazeTraining; episode: number } | null>(null)
  const count = run?.returns.length ?? 0
  const episode = run && picked?.run === run ? picked.episode : count - 1
  const path = run && episode >= 0 ? run.paths[episode] : undefined
  // Each newly chosen episode opens at its first step.
  const playback = usePlayback(Math.max(1, path?.length ?? 1), { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [path, pause, seek])
  const at = Math.min(playback.frame, Math.max(0, (path?.length ?? 1) - 1))

  const toggleWall = ([x, y]: [number, number]) => {
    const next = wallsConnect(name, walls, Math.round(x), Math.round(y))
    if (next) setLayout({ name, walls: next })
  }

  // What the agent knew after the chosen episode: max_a Q(s, a) in colour, the greedy action as an arrow where the
  // cell's actions differ (an untouched cell has no preference, so no arrow).
  const lo = useMemo(() => Math.floor(Math.min(...best.V.filter((_, s) => !task.model.terminal[s]))), [best, task])
  const overlay = useMemo(() => {
    if (!run || episode < 0) return null
    const q = run.q[episode]
    const n = shown.model.states
    const value = new Float64Array(n)
    const policy = new Int32Array(n)
    for (let s = 0; s < n; s++) {
      if (shown.model.terminal[s]) {
        value[s] = shown.model.terminalValue[s]
        policy[s] = -1
        continue
      }
      let a = 0
      let differ = false
      for (let b = 1; b < 4; b++) {
        if (q[s * 4 + b] !== q[s * 4]) differ = true
        if (q[s * 4 + b] > q[s * 4 + a]) a = b
      }
      value[s] = q[s * 4 + a]
      policy[s] = differ ? a : -1
    }
    return { value, policy }
  }, [run, episode, shown])

  const buildGrid = useCallback(
    (fig: Figure) => {
      const agentAt = path?.[at]
      return cartesian(
        [
          ...gridLayers(tokens, {
            width: shown.width,
            height: shown.height,
            kinds: shown.kinds,
            ...(overlay
              ? {
                  values: overlay.value,
                  range: [lo, 10] as [number, number],
                  label: '$\\max_a Q$',
                  policy: overlay.policy,
                }
              : {}),
            ...(path ? { route: path.slice(0, at + 1) } : {}),
          }),
          ...(agentAt === undefined
            ? []
            : [
                points([
                  {
                    name: 'agent',
                    x: [agentAt % shown.width],
                    y: [Math.floor(agentAt / shown.width)],
                    colour: tokens.tab1,
                    size: 14,
                  },
                ]),
              ]),
        ],
        { figure: fig, ...gridAxes(shown.width, shown.height) },
      )
    },
    [shown, overlay, lo, path, at, tokens],
  )

  const buildCurve = useCallback(
    (fig: Figure) => {
      const xs = run ? run.returns.map((_, i) => i + 1) : []
      const yRange = niceRange(padRange(extentOf(run?.returns ?? []) ?? [-100, 10], 0.04))
      return cartesian(
        run
          ? [
              lines([{ name: 'return', x: xs, y: run.returns, colour: tokens.tab0, width: 1 }]),
              points([
                {
                  name: 'chosen episode',
                  x: [episode + 1],
                  y: [run.returns[episode]],
                  colour: tokens.fg,
                  size: 9,
                },
              ]),
            ]
          : [],
        {
          figure: fig,
          x: { label: 'episode', limits: [1, Math.max(2, count)] },
          y: { label: 'return', limits: yRange },
        },
      )
    },
    [run, episode, count, tokens],
  )
  const buildLength = useCallback(
    (fig: Figure) =>
      cartesian(
        run
          ? [
              lines([
                { name: 'steps', x: run.lengths.map((_, i) => i + 1), y: run.lengths, colour: tokens.tab2, width: 1 },
              ]),
            ]
          : [],
        {
          figure: fig,
          x: { label: 'episode', limits: [1, Math.max(2, count)] },
          y: { label: 'steps in the episode', scale: 'log', limits: [1, MAX_STEPS] },
        },
      ),
    [run, count, tokens],
  )

  // With deterministic moves the shortest route has a known return: +10 at the goal and −1 for every other move.
  const last = best.route.at(-1)
  const shortest = slip === 0 && last !== undefined && task.kinds[last] === 'goal' ? best.route.length - 1 : null
  const status =
    trained === null
      ? 'Not trained yet: press Train.'
      : job.phase === 'running'
        ? `Training: ${Math.round(job.progress * 100)}%`
        : job.phase === 'error'
          ? `Training failed: ${String(job.error)}`
          : stale
            ? 'Settings or walls changed since this run: press Train to train with them.'
            : `${count} episodes of ${METHODS.find((m) => m.value === trained.input.method)?.label}`

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Solving a maze"
      purpose="Q-learning and SARSA learn a maze from sampled steps; the values and the greedy policy spread back from the goal one visited cell at a time."
      caption="Each move pays −1, entering the goal pays +10 and ends the episode, and entering a trap pays −20 and returns the agent to the start. With slip, a move goes sideways with that probability. Colour is $\max_a Q(s, a)$ after the chosen episode and arrows are the greedy policy; cells without an arrow have not been updated yet. The orange path is the chosen episode up to the player's step, one arrow per move, counted when a move repeats, and the orange dot is the agent; each chosen episode opens at its first step and play walks it. Below: the return and the number of steps of each episode; drag the vertical line to choose the episode (the last by default). Click a cell to add or remove a wall; a changed maze or setting is trained from $Q = 0$ when Train is pressed again."
      playback={playback}
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · maze and agent" columns={4} collapsible={false}>
            <Select label="maze" value={name} options={MAZE_OPTIONS} onChange={(v) => set({ maze: v })} />
            <Select label="method" value={method} options={METHODS} onChange={(v) => set({ method: v })} />
            <NumberField
              label="discount $\gamma$"
              value={gamma}
              onChange={(v) => set({ gamma: v })}
              min={0.8}
              max={0.99}
              step={0.01}
            />
            <NumberField
              label="slip probability"
              value={slip}
              onChange={(v) => set({ slip: v })}
              min={0}
              max={0.3}
              step={0.01}
            />
            <NumberField
              label="step size $\alpha$"
              value={alpha}
              onChange={(v) => set({ alpha: v })}
              min={0.01}
              max={1}
              log
              ladder={[0.1, 0.25, 0.5, 1]}
            />
            <NumberField
              label="exploration $\varepsilon$"
              value={epsilon}
              onChange={(v) => set({ epsilon: v })}
              min={0}
              max={0.5}
              step={0.01}
            />
            <Toggle
              label="decay $\varepsilon$ as $\varepsilon / (1 + e/10)$"
              value={decay}
              onChange={(v) => set({ decay: v })}
            />
          </ControlPanel>
          <ControlPanel title="2 · training run" columns={4} collapsible={false}>
            <NumberField
              label="episodes"
              value={episodes}
              onChange={(v) => set({ episodes: v })}
              min={10}
              max={5000}
              integer
              ladder={[100, 300, 1000, 3000]}
            />
            <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={999} integer />
            <div className="flex flex-wrap items-center gap-2">
              <Button
                size="sm"
                variant={trained === null || stale ? 'default' : 'outline'}
                onClick={() => setTrained({ input: settings, task })}
              >
                Train
              </Button>
              <Button variant="outline" size="sm" onClick={() => setLayout({ name, walls: presetWalls(name) })}>
                Reset walls
              </Button>
            </div>
          </ControlPanel>
          <p className="text-sm text-muted-foreground">{status}</p>
          {path && (
            <Player controller={playback} stamp={(f) => `episode ${episode + 1}, step ${f} of ${path.length - 1}`} />
          )}
        </div>
      }
      readouts={[
        { label: '$v_*$(start) by value iteration', value: formatNumber(best.V[task.start]) },
        {
          label: 'shortest route (moves, return)',
          value: shortest === null ? '–' : `${shortest}, ${formatNumber(10 - (shortest - 1))}`,
        },
        ...(run && episode >= 0
          ? [
              {
                label: `episode ${episode + 1}: return, steps, $\\varepsilon$`,
                value: `${formatNumber(run.returns[episode])}, ${run.lengths[episode]}, ${formatNumber(run.epsilons[episode])}`,
              },
            ]
          : []),
      ]}
    >
      <div className="flex w-full flex-col gap-3">
        <div
          className="mx-auto w-full"
          style={{ maxWidth: Math.round((420 * shown.width) / shown.height) + 80 }}
          role="img"
          aria-label="The maze: walls, traps, the start and the goal, with the learnt values, the greedy policy and the chosen episode"
        >
          <ResponsiveChart
            aspect={(shown.width + 1.6) / shown.height}
            build={buildGrid}
            overlay={<ClickCell onClick={toggleWall} />}
          />
        </div>
        {run && (
          <div className="grid gap-4 md:grid-cols-2">
            <ResponsiveChart
              className="min-w-0"
              aspect={360 / 220}
              build={buildCurve}
              overlay={
                <DraggableLine
                  colour={tokens.tab3}
                  axis="x"
                  value={episode + 1}
                  onChange={(x) => setPicked({ run, episode: Math.min(count, Math.max(1, Math.round(x))) - 1 })}
                  min={1}
                  max={count}
                  step={1}
                  label="episode"
                />
              }
            />
            <ResponsiveChart className="min-w-0" aspect={360 / 220} build={buildLength} />
          </div>
        )}
      </div>
    </FigureFrame>
  )
}
