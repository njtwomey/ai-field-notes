/**
 * The environment protocol on a maze: a random or Q-learning agent (omai-engine agents) trained in one run of omai's
 * `trainingAlgorithm` on a `makeGridWorld` maze, stepped one environment step at a time, against value iteration on
 * the maze's own model (`mdpFromEnv`, `valueIteration`). The grids are omai-render `worldView` scenes.
 */
import { useCallback, useEffect, useMemo } from 'react'
import { qLearning, randomAgent } from 'omai-engine/agents'
import { makeGridWorld } from 'omai-engine/environments'
import { mdpFromEnv, timeLimit, trainingAlgorithm, valueIteration, type Agent } from 'omai-engine/rl'
import { iterate } from 'omai-engine/trace'
import { aimaGridWorld } from 'omai-engine/worlds'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { worldView } from 'omai-render/gym'
import {
  Choice,
  DraggableLine,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  SceneView,
  Select,
  Toggle,
  usePlayback,
  useParams,
  useTokens,
} from 'omai-render/react'
import { divergingRamp, interpolateColours } from 'omai-render/theme'

/** The maze layouts, top row first (`#` wall, `S` start, `G` goal, `T` trap). */
const MAZES = {
  small: ['.....', '.###.', '.#G#.', '.#.#.', 'S....'],
  classic: ['.....#...G', '.###.#.##.', '.#...#....', '.#.####.#.', '.#......#.', 'S..####...'],
  traps: ['S..T....', '.#.#.##.', '.#...T..', '.####.#.', '......#G'],
} as const
type Layout = keyof typeof MAZES
const LAYOUTS: { value: Layout; label: string }[] = [
  { value: 'small', label: 'small 5 × 5' },
  { value: 'classic', label: 'classic 10 × 6' },
  { value: 'traps', label: 'traps 8 × 5' },
]
type AgentKind = 'q' | 'random'
const AGENTS: { value: AgentKind; label: string }[] = [
  { value: 'q', label: 'Q-learning' },
  { value: 'random', label: 'random' },
]

const EPISODES = 150
const MAX_STEPS = 15000
const SEED = 0
const CELL = 36

/** What the figure keeps of each environment step of the run. */
type Rollout = {
  /** The agent's cell after the step (the goal when the step ended the episode there). */
  readonly cell: Int32Array
  /** Episodes finished by the end of the step. */
  readonly episode: Int32Array
  /** Whether the step ended an episode. */
  readonly ended: Uint8Array
  /** The return of the current episode so far (its final return on the step that ended it). */
  readonly ret: Float64Array
  /** The action values after the step, Q[cell · 4 + action] (none for the random agent). */
  readonly q: Float32Array[] | null
  /** The return of each finished episode and the step that finished it. */
  readonly returns: number[]
  readonly endStep: number[]
  readonly start: number
}

/** Run the agent for EPISODES episodes (or MAX_STEPS steps) and keep every step. */
function rollout(rows: readonly string[], gamma: number, kind: AgentKind, epsilon: number, alpha: number): Rollout {
  const cells = rows.length * rows[0].length
  const horizon = 4 * cells
  const goal = rows.join('').indexOf('G')
  const start = rows.join('').indexOf('S')
  const env = timeLimit(makeGridWorld(worldOptions(rows)), horizon)
  const cell: number[] = []
  const episode: number[] = []
  const ended: number[] = []
  const ret: number[] = []
  const q: Float32Array[] = []
  const record = <G,>(agent: Agent<G, number, number>) => {
    const algorithm = trainingAlgorithm(env, agent, { episodes: EPISODES, checkpoints: false })
    for (const { state } of iterate(algorithm, { seed: SEED, maxSteps: MAX_STEPS })) {
      const done = state.episode > (episode.at(-1) ?? 0)
      const lastLength = state.lengths.at(-1) ?? 0
      cell.push(done ? (lastLength < horizon && goal >= 0 ? goal : state.observation) : state.observation)
      episode.push(state.episode)
      ended.push(done ? 1 : 0)
      ret.push(done ? (state.returns.at(-1) ?? 0) : state.episodeReturn)
      const Q = (state.agent as { Q?: Float64Array } | null)?.Q
      if (Q) q.push(Float32Array.from(Q))
    }
  }
  if (kind === 'q') record(qLearning(env, { epsilon, alpha, gamma }))
  else record(randomAgent(env))
  const returns: number[] = []
  const endStep: number[] = []
  ended.forEach((e, i) => {
    if (!e) return
    returns.push(ret[i])
    endStep.push(i)
  })
  return {
    cell: Int32Array.from(cell),
    episode: Int32Array.from(episode),
    ended: Uint8Array.from(ended),
    ret: Float64Array.from(ret),
    q: q.length === cell.length ? q : null,
    returns,
    endStep,
    start,
  }
}

/** The maze as an omai grid world: each move −1, the goal +10 and the end of the episode, a trap −20 and back to start. */
const worldOptions = (rows: readonly string[]) => ({
  map: rows,
  slip: 0,
  stepReward: -1,
  goalReward: 10,
  pitReward: -20,
  hazard: 'start' as const,
})

/** The greedy action and max_a Q of each open cell (−1 and NaN at walls and the goal). */
function greedy(rows: readonly string[], Q: ArrayLike<number>): { policy: number[]; values: number[] } {
  const flat = rows.join('')
  const policy: number[] = []
  const values: number[] = []
  for (let c = 0; c < flat.length; c++) {
    if (flat[c] === '#' || flat[c] === 'G') {
      policy.push(-1)
      values.push(flat[c] === 'G' ? 0 : Number.NaN)
      continue
    }
    const row = [0, 1, 2, 3].map((a) => Q[c * 4 + a] ?? 0)
    const best = Math.max(...row)
    policy.push(row.indexOf(best))
    values.push(best)
  }
  return { policy, values }
}

export function MazeAgentSpecimen() {
  const t = useTokens()
  const { values, set } = useParams({
    layout: 'small' as Layout,
    agent: 'q' as AgentKind,
    gamma: 0.95,
    epsilon: 0.1,
    alpha: 0.5,
    overlay: false as boolean,
  })
  const { layout, agent: kind, gamma, epsilon, alpha, overlay } = values
  const rows = MAZES[layout]
  const flat = rows.join('')
  const run = useMemo(() => rollout(rows, gamma, kind, epsilon, alpha), [rows, gamma, kind, epsilon, alpha])
  const steps = run.cell.length
  const playback = usePlayback(steps, { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [run, pause, seek])
  const at = Math.min(playback.frame, steps - 1)

  const world = useMemo(() => aimaGridWorld(worldOptions(rows)).world, [rows])
  const optimal = useMemo(
    () => valueIteration(mdpFromEnv(makeGridWorld(worldOptions(rows)), gamma), { tol: 1e-9 }),
    [rows, gamma],
  )
  const optimalView = useMemo(() => {
    const Q = optimal.Q.flat()
    const g = greedy(rows, Q)
    return { ...g, Q }
  }, [optimal, rows])
  const vMax = useMemo(() => Math.max(1e-9, ...optimalView.values.filter(Number.isFinite).map(Math.abs)), [optimalView])
  const ramp = useMemo(() => [...divergingRamp('rdbu')].reverse(), [])
  const valueStyle = useMemo(
    () => ({
      fill: (_v: number, u: number) => interpolateColours(ramp, u) as `#${string}`,
      range: [-vMax, vMax] as const,
      maxOpacity: 0.8,
    }),
    [ramp, vMax],
  )

  // The current episode's cells up to this step: from its first step (after the reset that followed the last episode).
  const trail = useMemo(() => {
    let k = at
    while (k > 0 && !run.ended[k - 1]) k--
    const cells = [k === 0 ? run.start : run.cell[k - 1]]
    for (let i = k; i <= at; i++) cells.push(run.cell[i])
    return cells
  }, [at, run])

  const learnt = useMemo(() => (run.q ? greedy(rows, run.q[at]) : null), [run, rows, at])
  const agreement = useMemo(() => {
    if (!learnt) return null
    let active = 0
    let good = 0
    for (let c = 0; c < flat.length; c++) {
      if (flat[c] === '#' || flat[c] === 'G') continue
      active++
      const row = [0, 1, 2, 3].map((a) => optimalView.Q[c * 4 + a] ?? 0)
      if ((row[learnt.policy[c]] ?? -Infinity) >= Math.max(...row) - 1e-6) good++
    }
    return good / active
  }, [learnt, flat, optimalView])
  const showValues = overlay && learnt !== null
  const agentName = kind === 'q' ? 'Q-learning' : 'random'

  const agentScene = useMemo(
    () =>
      worldView(world, {
        cell: CELL,
        agent: trail.at(-1),
        path: trail,
        ...(showValues && learnt ? { values: learnt.values, valueStyle, policy: learnt.policy } : {}),
      }),
    [world, trail, showValues, learnt, valueStyle],
  )
  const optimalScene = useMemo(
    () =>
      worldView(world, {
        cell: CELL,
        values: optimalView.values,
        valueStyle,
        policy: optimalView.policy,
        labels: optimalView.values.map((v, c) => (flat[c] === '#' ? Number.NaN : v)),
      }),
    [world, optimalView, valueStyle, flat],
  )

  const episodeNow = run.episode[at] + (run.ended[at] ? 0 : 1)
  const buildCurve = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'return per episode',
              x: run.returns.map((_, e) => e + 1),
              y: run.returns,
              colour: t.tab0,
            },
          ]),
          points([
            {
              name: 'this episode',
              x: [episodeNow],
              y: [run.returns[episodeNow - 1] ?? run.ret[at]],
              colour: t.fg,
              size: 9,
            },
          ]),
        ],
        {
          figure: fig,
          legend: false,
          x: { label: 'episode', limits: [1, Math.max(2, run.returns.length + 1)] },
          y: { label: 'return (sum of rewards)' },
        },
      ),
    [run, episodeNow, at, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Environment × agent: a maze"
      purpose="One training loop runs any agent in any environment: the maze declares its observation and action domains, the agent reads them, and every step is reproducible from the seed. Q-learning's greedy policy approaches the one value iteration computes from the maze's explicit model; the random agent never improves."
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap items-end gap-3">
            <Select label="1 · maze" value={layout} options={LAYOUTS} onChange={(v) => set({ layout: v })} />
            <Choice label="agent" value={kind} options={AGENTS} onChange={(v) => set({ agent: v })} />
            <NumberField
              label="discount γ"
              value={gamma}
              onChange={(v) => set({ gamma: v })}
              min={0}
              max={0.99}
              step={0.01}
              ladder={[0.9, 0.95, 0.99]}
            />
            {kind === 'q' && (
              <NumberField
                label="exploration ε"
                value={epsilon}
                onChange={(v) => set({ epsilon: v })}
                min={0}
                max={1}
                step={0.05}
                ladder={[0.01, 0.05, 0.1, 0.2]}
              />
            )}
            {kind === 'q' && (
              <NumberField
                label="step size α"
                value={alpha}
                onChange={(v) => set({ alpha: v })}
                min={0.01}
                max={1}
                step={0.05}
                ladder={[0.05, 0.1, 0.5, 1]}
              />
            )}
            <Toggle label="2 · values and greedy policy" value={overlay} onChange={(v) => set({ overlay: v })} />
          </div>
          <Player controller={playback} stamp={(k) => `step ${k} of ${steps - 1}`} />
        </div>
      }
      playback={playback}
      readouts={[
        { label: 'step', value: at },
        { label: 'episode', value: episodeNow },
        { label: 'return so far', value: run.ret[at].toFixed(0) },
        { label: 'episodes run', value: run.returns.length },
        {
          label: 'greedy actions optimal',
          value: agreement === null ? '—' : `${(100 * agreement).toFixed(0)} %`,
        },
      ]}
      caption={`Play, step or drag the episode line. omai trainingAlgorithm of ${agentName} on makeGridWorld('${layout}') (goal +10, trap −20 and back to start, step −1; truncated after ${4 * flat.length} steps), ${EPISODES} episodes or ${MAX_STEPS} steps from seed ${SEED}. Left: the agent and its path this episode; reveal "values and greedy policy" to shade cells by max_a Q (blue high, red low) and draw the agent's greedy policy. Right: V* (shaded and printed) and π* by value iteration on the maze's model (mdpFromEnv). Below: return per episode.`}
    >
      <div className="flex flex-col gap-3">
        <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
          <div className="flex flex-col items-center gap-1">
            <div className="text-xs text-muted-foreground">
              {showValues ? `${agentName}: max Q, greedy` : agentName}
            </div>
            <SceneView scene={agentScene} />
          </div>
          <div className="flex flex-col items-center gap-1">
            <div className="text-xs text-muted-foreground">value iteration on the maze's model: V* and π*</div>
            <SceneView scene={optimalScene} />
          </div>
        </div>
        <ResponsiveChart
          aspect={720 / 200}
          narrowAspect={1.8}
          build={buildCurve}
          overlay={
            run.returns.length > 0 ? (
              <DraggableLine
                axis="x"
                value={episodeNow}
                onChange={(v) => {
                  const e = Math.max(1, Math.round(v))
                  pause()
                  seek(run.endStep[Math.min(e, run.endStep.length) - 1] ?? 0)
                }}
                min={1}
                max={run.returns.length}
                step={1}
                label="episode"
              />
            ) : undefined
          }
        />
      </div>
    </FigureFrame>
  )
}
