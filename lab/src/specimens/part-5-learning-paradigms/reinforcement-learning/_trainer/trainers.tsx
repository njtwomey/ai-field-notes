/**
 * Training runs in a maze and on a Bernoulli bandit, on omai-engine's environments and agents: the maze is an omai grid
 * world (`makeGridWorld`, cell observations, moves up, right, down, left), trained episode by episode by
 * `trainingAlgorithm` in slices of the page's frames (`useJob` with a generator stage); the bandit is
 * `bernoulliBandit` pulled by `banditAlgorithm`, whose regret comes from the environment's oracle.
 */
import { useCallback, useEffect, useMemo, useState } from 'react'
import {
  banditAlgorithm,
  epsilonGreedyBandit,
  exp3,
  expectedSarsa,
  klUcb,
  monteCarloControl,
  nStepSarsa,
  qLearning,
  randomAgent,
  sarsa,
  thompsonBernoulli,
  ucb1,
} from 'omai-engine/agents'
import { bernoulliBandit, makeGridWorld } from 'omai-engine/environments'
import { keyFromPath } from 'omai-engine/random'
import { type Agent, timeLimit, trainingAlgorithm } from 'omai-engine/rl'
import { iterate, runAlgorithm } from 'omai-engine/trace'
import { aimaGridWorld, policyPath } from 'omai-engine/worlds'
import { cartesian, heatmap, histogram, lines, points, vectorField } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  useJob,
  usePlayback,
  useParams,
  useTokens,
  Choice,
  Select,
} from 'omai-render/react'
import { slot } from '@lab/kit/plot/data'
import { formatValue } from '@lab/views/format'

// ── The maze ─────────────────────────────────────────────────────────────────────────────────────────────────────────

/** The maze layouts, top row first (`#` wall, `S` start, `G` goal, `T` trap). */
const MAZES = {
  small: ['.....', '.###.', '.#G#.', '.#.#.', 'S....'],
  classic: ['.....#...G', '.###.#.##.', '.#...#....', '.#.####.#.', '.#......#.', 'S..####...'],
  traps: ['S..T....', '.#.#.##.', '.#...T..', '.####.#.', '......#G'],
} as const
type MazeKey = keyof typeof MAZES
const MAZE_OPTIONS = [
  { value: 'small' as const, label: 'small 5 × 5' },
  { value: 'classic' as const, label: 'classic 10 × 6' },
  { value: 'traps' as const, label: 'traps 8 × 5' },
]

/** The maze agents, with their labels. */
const MAZE_AGENTS = {
  qLearning: 'Q-learning',
  sarsa: 'SARSA',
  expectedSarsa: 'expected SARSA',
  nStepSarsa: '4-step SARSA',
  monteCarloControl: 'Monte Carlo control',
  random: 'random',
} as const
type MazeAgentKey = keyof typeof MAZE_AGENTS
const MAZE_AGENT_OPTIONS = (Object.keys(MAZE_AGENTS) as MazeAgentKey[]).map((value) => ({
  value,
  label: MAZE_AGENTS[value],
}))

type MazeRun = {
  /** The return and length of each episode. */
  readonly returns: number[]
  readonly lengths: number[]
  /** The action values after each episode, Q[cell · 4 + action] (none for the random agent). */
  readonly q: (Float64Array | null)[]
  /** The cells each episode visited, from its start (omai's numbering, row by row from the top). */
  readonly paths: number[][]
}

type MazeSetup = {
  readonly layout: MazeKey
  readonly slip: number
  readonly agent: MazeAgentKey
  readonly epsilon: number
  readonly alpha: number
  readonly episodes: number
  readonly seed: number
}

/** The grid world: each move −1, the goal +10 and the end of the episode, a trap −20 and back to the start. */
const worldOptions = (rows: readonly string[], slip: number) => ({
  map: rows,
  slip: slip / 2,
  stepReward: -1,
  goalReward: 10,
  pitReward: -20,
  hazard: 'start' as const,
})

/** Train the agent on the maze, keeping the values and the cells of every episode; yields the fraction done. */
function* trainMaze(setup: MazeSetup): Generator<number, MazeRun> {
  const rows = MAZES[setup.layout]
  const width = rows[0].length
  const cells = width * rows.length
  // The longest episode: four times the number of cells.
  const horizon = 4 * cells
  const goal = rows.join('').indexOf('G')
  const env = timeLimit(makeGridWorld(worldOptions(rows, setup.slip)), horizon)
  const tabular = { epsilon: setup.epsilon, alpha: setup.alpha }
  function* run<G>(agent: Agent<G, number, number>): Generator<number, MazeRun> {
    const out: MazeRun = { returns: [], lengths: [], q: [], paths: [] }
    let episode = 0
    let path: number[] = []
    let last: { returns: readonly number[]; lengths: readonly number[] } = { returns: [], lengths: [] }
    const algorithm = trainingAlgorithm(env, agent, { episodes: setup.episodes, checkpoints: false })
    const steps = iterate(algorithm, { seed: setup.seed, maxSteps: setup.episodes * horizon + 1 })
    for (const { t, state } of steps) {
      if (t === 0) path = [state.observation]
      else if (state.episode === episode) path.push(state.observation)
      else {
        // The episode just ended: the goal ends it (its cell is not observed), the time limit cuts it.
        if ((state.lengths[state.lengths.length - 1] ?? 0) < horizon && goal >= 0) path.push(goal)
        out.paths.push(path)
        const Q = (state.agent as { Q?: Float64Array }).Q
        out.q.push(Q ? Float64Array.from(Q) : null)
        episode = state.episode
        path = [state.observation]
        if (episode % 5 === 0) yield episode / setup.episodes
      }
      last = state
    }
    return { ...out, returns: [...last.returns], lengths: [...last.lengths] }
  }
  switch (setup.agent) {
    case 'sarsa':
      return yield* run(sarsa(env, tabular))
    case 'expectedSarsa':
      return yield* run(expectedSarsa(env, tabular))
    case 'nStepSarsa':
      return yield* run(nStepSarsa(env, { ...tabular, n: 4 }))
    case 'monteCarloControl':
      return yield* run(monteCarloControl(env, { epsilon: setup.epsilon }))
    case 'random':
      return yield* run(randomAgent(env))
    default:
      return yield* run(qLearning(env, tabular))
  }
}

/** The cell kinds as codes for the map: 0 open, 1 wall, 2 start, 3 goal, 4 trap (row 0 of the map at the top). */
const KIND_CODE: Readonly<Record<string, number>> = { '#': 1, S: 2, G: 3, T: 4 }

/** The greedy action of each cell from Q (−1 where Q is flat at its start). */
const greedy = (Q: Float64Array, cells: number): number[] =>
  Array.from({ length: cells }, (_, c) => {
    const row = [0, 1, 2, 3].map((a) => Q[c * 4 + a] ?? 0)
    const best = Math.max(...row)
    return row.every((v) => v === row[0]) ? -1 : row.indexOf(best)
  })

/** A move's offset on the chart (x right, y up): up, right, down, left. */
const MOVE: readonly (readonly [number, number])[] = [
  [0, 1],
  [1, 0],
  [0, -1],
  [-1, 0],
]

export function MazeTrainerSpecimen() {
  const t = useTokens()
  const { values, set } = useParams({
    layout: 'classic' as MazeKey,
    slip: 0,
    agent: 'qLearning' as MazeAgentKey,
    epsilon: 0.1,
    alpha: 0.5,
    episodes: 300,
    seed: 0,
    view: 'episode' as 'episode' | 'greedy',
  })
  const { layout, slip, agent, epsilon, alpha, episodes, seed, view } = values
  const rows = MAZES[layout]
  const width = rows[0].length
  const height = rows.length
  const stages = useMemo(
    () => [
      {
        name: 'training',
        run: () => trainMaze({ layout, slip, agent, epsilon, alpha, episodes, seed }),
      },
    ],
    [layout, slip, agent, epsilon, alpha, episodes, seed],
  )
  const job = useJob<MazeRun>({ stages, inputs: [stages] })
  // Keep the last finished run on screen while the next trains.
  const [shown, setShown] = useState<MazeRun | null>(null)
  if (job.phase === 'done' && job.result && job.result !== shown) setShown(job.result)
  const run = shown
  const count = run?.returns.length ?? 0
  const [picked, setPicked] = useState(-1)
  const episode = count === 0 ? 0 : picked < 0 || picked >= count ? count - 1 : picked

  // The cells to replay: the episode as it happened, or the greedy route from the start with the values after it.
  const world = useMemo(() => aimaGridWorld(worldOptions(rows, slip)).world, [rows, slip])
  const start = rows.join('').indexOf('S')
  const policy = useMemo(() => {
    const Q = run?.q[episode]
    return Q ? greedy(Q, width * height) : null
  }, [run, episode, width, height])
  const route = useMemo(() => {
    if (!run) return []
    if (view === 'episode') return run.paths[episode] ?? []
    return policy ? policyPath(world, policy, start) : [start]
  }, [run, view, episode, policy, world, start])
  const playback = usePlayback(Math.max(1, route.length), { fps: 8 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [route, pause, seek])
  const at = Math.min(playback.frame, Math.max(0, route.length - 1))

  const xy = useCallback(
    (c: number): [number, number] => [c % width, height - 1 - Math.floor(c / width)],
    [width, height],
  )
  const mapLayer = useMemo(
    () =>
      heatmap(
        Array.from({ length: height }, (_, i) => [...(rows[height - 1 - i] ?? '')].map((ch) => KIND_CODE[ch] ?? 0)),
        {
          x: Array.from({ length: width }, (_, j) => j),
          y: Array.from({ length: height }, (_, i) => i),
          smooth: 'cells',
          ramp: [t.bg, t.fg, t.tab0, t.tab2, t.tab7],
          range: [0, 4],
          colourBar: false,
          label: 'cell',
        },
      ),
    [rows, width, height, t],
  )
  const buildMap = useCallback(
    (fig: Figure) => {
      const seen = route.slice(0, at + 1).map(xy)
      const arrows = policy
        ? policy.flatMap((a, c) => {
            const [x, y] = xy(c)
            const m = MOVE[a]
            const ch = rows[Math.floor(c / width)]?.[c % width]
            return m && ch !== '#' && ch !== 'G'
              ? [
                  {
                    from: [x - 0.25 * m[0], y - 0.25 * m[1]] as [number, number],
                    to: [x + 0.25 * m[0], y + 0.25 * m[1]] as [number, number],
                    magnitude: 1,
                  },
                ]
              : []
          })
        : []
      const here = seen[seen.length - 1]
      return cartesian(
        [
          mapLayer,
          ...(arrows.length > 0 ? [vectorField(arrows, { colour: t.muted, head: 5, width: 1 })] : []),
          ...(seen.length > 0
            ? [
                lines([
                  {
                    name: view === 'episode' ? 'episode' : 'greedy route',
                    x: seen.map((p) => p[0]),
                    y: seen.map((p) => p[1]),
                    colour: t.tab1,
                    width: 2,
                  },
                ]),
                points([{ name: 'agent', x: [here?.[0] ?? 0], y: [here?.[1] ?? 0], colour: t.tab1, size: 14 }]),
              ]
            : []),
        ],
        {
          figure: fig,
          aspect: 'equal',
          legend: false,
          x: { limits: [-0.5, width - 0.5], show: false, splitLine: false },
          y: { limits: [-0.5, height - 0.5], show: false, splitLine: false },
        },
      )
    },
    [route, at, xy, policy, rows, width, mapLayer, view, t],
  )
  const buildCurve = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'return per episode',
              x: run?.returns.map((_, i) => i + 1) ?? [],
              y: run?.returns ?? [],
              colour: t.tab0,
            },
          ]),
          points([{ name: 'picked', x: [episode + 1], y: [run?.returns[episode] ?? 0], colour: t.fg, size: 9 }]),
        ],
        {
          figure: fig,
          legend: false,
          x: { label: 'episode', limits: [1, Math.max(2, episodes)] },
          y: { label: 'return' },
        },
      ),
    [run, episode, episodes, t],
  )
  const status =
    job.phase === 'running'
      ? `training… ${Math.round(100 * job.progress)}%`
      : job.phase === 'error'
        ? 'failed'
        : 'trained'
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Train in the maze, then play any episode"
      purpose="Training runs in slices of the page's frames and draws its learning curve; picking an episode on the curve replays that episode as it happened, or follows the greedy policy as it stood then."
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap items-end gap-3">
            <Select label="1 · maze" value={layout} options={MAZE_OPTIONS} onChange={(v) => set({ layout: v })} />
            <NumberField
              label="slip probability"
              value={slip}
              onChange={(v) => set({ slip: v })}
              min={0}
              max={0.4}
              step={0.01}
            />
            <Select label="agent" value={agent} options={MAZE_AGENT_OPTIONS} onChange={(v) => set({ agent: v })} />
            {agent !== 'random' && (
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
            {agent !== 'random' && agent !== 'monteCarloControl' && (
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
          </div>
          <div className="flex flex-wrap items-end gap-3">
            <NumberField
              label="2 · episodes"
              value={episodes}
              onChange={(v) => set({ episodes: v })}
              min={10}
              max={3000}
              step={1}
              integer
              ladder={[100, 300, 1000]}
            />
            <NumberField
              label="seed"
              value={seed}
              onChange={(v) => set({ seed: v })}
              min={0}
              max={999}
              step={1}
              integer
            />
            <Choice
              label="3 · show"
              value={view}
              options={[
                { value: 'episode' as const, label: 'the episode' },
                { value: 'greedy' as const, label: 'greedy route then' },
              ]}
              onChange={(v) => set({ view: v })}
            />
          </div>
          <Player controller={playback} stamp={(k) => `step ${k} of ${Math.max(0, route.length - 1)}`} />
        </div>
      }
      playback={playback}
      readouts={[
        { label: 'status', value: status },
        { label: 'episode', value: count === 0 ? '—' : `${episode + 1} of ${count}` },
        { label: 'return', value: formatValue(run?.returns[episode] ?? Number.NaN) },
        { label: 'length', value: formatValue(run?.lengths[episode] ?? Number.NaN) },
        { label: 'cell', value: route.length > 0 ? `(${xy(route[at] ?? 0).join(', ')})` : '—' },
      ]}
      caption={`omai makeGridWorld on the '${layout}' maze (goal +10, trap −20 and back to start, each step −1; a move slips to either side with probability slip / 2; episodes end at the goal or after ${4 * width * height} steps) and ${MAZE_AGENTS[agent]}. Drag the vertical line on the learning curve to pick an episode; the map replays its cells (or the greedy route from the start with the values after that episode), with the greedy action of each cell as a grey arrow. Walls are ink, the start blue, the goal green, traps red.`}
    >
      <div className="grid grid-cols-1 gap-2 md:grid-cols-[3fr_2fr]">
        <ResponsiveChart
          aspect={1.8}
          build={buildCurve}
          overlay={
            count > 0 ? (
              <DraggableLine
                axis="x"
                value={episode + 1}
                onChange={(v) => setPicked(Math.round(v) - 1)}
                min={1}
                max={count}
                step={1}
                label="episode"
              />
            ) : undefined
          }
        />
        <ResponsiveChart aspect={width / height} build={buildMap} />
      </div>
    </FigureFrame>
  )
}

// ── The bandit ───────────────────────────────────────────────────────────────────────────────────────────────────────

const BANDIT_AGENTS = {
  ucb1: 'UCB1',
  klUcb: 'KL-UCB',
  thompsonBernoulli: 'Thompson sampling',
  epsilonGreedy: 'ε-greedy',
  exp3: 'EXP3',
} as const
type BanditAgentKey = keyof typeof BANDIT_AGENTS
const BANDIT_AGENT_OPTIONS = (Object.keys(BANDIT_AGENTS) as BanditAgentKey[]).map((value) => ({
  value,
  label: BANDIT_AGENTS[value],
}))

/** A moving average over the last w values (shorter at the start). */
const movingAverage = (v: readonly number[], w: number) => {
  let s = 0
  return v.map((x, i) => {
    s += x - (i >= w ? (v[i - w] ?? 0) : 0)
    return s / Math.min(i + 1, w)
  })
}

export function BanditTrainerSpecimen() {
  const t = useTokens()
  const { values, set } = useParams({
    m1: 0.3,
    m2: 0.5,
    m3: 0.6,
    agent: 'ucb1' as BanditAgentKey,
    rounds: 1000,
    seed: 0,
  })
  const { m1, m2, m3, agent, rounds, seed } = values
  const run = useMemo(() => {
    const env = bernoulliBandit.create({ probs: [m1, m2, m3] })
    const policy =
      agent === 'klUcb'
        ? klUcb(env)
        : agent === 'thompsonBernoulli'
          ? thompsonBernoulli(env)
          : agent === 'epsilonGreedy'
            ? epsilonGreedyBandit(env)
            : agent === 'exp3'
              ? exp3(env)
              : ucb1(env)
    const s = runAlgorithm(banditAlgorithm(env, policy, { pulls: rounds, key: keyFromPath(0, 'lab-bandit', seed) }), {
      maxSteps: rounds,
    }).state
    return { actions: [...s.actions], rewards: [...s.rewards], regret: [...s.regret] }
  }, [m1, m2, m3, agent, rounds, seed])
  const [picked, setPicked] = useState(-1)
  const round = picked < 0 || picked >= run.actions.length ? run.actions.length - 1 : picked
  const xs = useMemo(() => run.rewards.map((_, i) => i + 1), [run])
  const average = useMemo(() => movingAverage(run.rewards, 50), [run])
  const pulls = useMemo(() => {
    const n = [0, 0, 0]
    for (let i = 0; i <= round; i++) n[run.actions[i] ?? 0] = (n[run.actions[i] ?? 0] ?? 0) + 1
    return n
  }, [run, round])
  const arm = run.actions[round] ?? 0
  const buildCurves = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'reward (mean of the last 50 rounds)', x: xs, y: average, colour: t.tab0 },
            { name: 'cumulative regret ÷ 100', x: xs, y: run.regret.map((r) => r / 100), colour: t.tab1 },
          ]),
          points([{ name: 'picked', x: [round + 1], y: [average[round] ?? 0], colour: t.fg, size: 9 }]),
        ],
        { figure: fig, x: { label: 'round', limits: [1, Math.max(2, rounds)] }, y: { label: 'reward, regret ÷ 100' } },
      ),
    [xs, average, run, round, rounds, t],
  )
  const buildPulls = useCallback(
    (fig: Figure) =>
      cartesian(
        [0, 1, 2].map((k) =>
          histogram([k], {
            bins: [k - 0.4, k + 0.4],
            weights: [pulls[k] ?? 0],
            name: k === arm ? `arm ${k + 1} (pulled at round ${round + 1})` : `arm ${k + 1}`,
            colour: k === arm ? t.fg : slot(t, k),
          }),
        ),
        {
          figure: fig,
          legend: false,
          x: {
            label: 'arm',
            limits: [-0.6, 2.6],
            format: (v: number) => (Number.isInteger(v) ? `μ${['₁', '₂', '₃'][v] ?? ''}` : ''),
          },
          y: { label: `pulls up to round ${round + 1}` },
        },
      ),
    [pulls, arm, round, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Train a bandit policy, then inspect any round"
      purpose="Each episode of a bandit is one pull; the learning curve is the reward per round and the cumulative regret, and picking a round shows the pulls up to it and the arm pulled then."
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap items-end gap-3">
            <NumberField label="μ₁" value={m1} onChange={(v) => set({ m1: v })} min={0.05} max={0.95} step={0.01} />
            <NumberField label="μ₂" value={m2} onChange={(v) => set({ m2: v })} min={0.05} max={0.95} step={0.01} />
            <NumberField label="μ₃" value={m3} onChange={(v) => set({ m3: v })} min={0.05} max={0.95} step={0.01} />
            <Select label="policy" value={agent} options={BANDIT_AGENT_OPTIONS} onChange={(v) => set({ agent: v })} />
          </div>
          <div className="flex flex-wrap items-end gap-3">
            <NumberField
              label="2 · rounds"
              value={rounds}
              onChange={(v) => set({ rounds: v })}
              min={10}
              max={20000}
              step={1}
              integer
              ladder={[300, 1000, 5000]}
            />
            <NumberField
              label="seed"
              value={seed}
              onChange={(v) => set({ seed: v })}
              min={0}
              max={999}
              step={1}
              integer
            />
          </div>
        </div>
      }
      readouts={[
        { label: 'round', value: `${round + 1} of ${run.actions.length}` },
        { label: 'arm pulled', value: `${arm + 1}` },
        { label: 'reward', value: formatValue(run.rewards[round] ?? Number.NaN) },
        { label: 'regret so far', value: formatValue(Number((run.regret[round] ?? 0).toPrecision(4))) },
      ]}
      caption={`omai bernoulliBandit with means ${m1}, ${m2}, ${m3} and ${BANDIT_AGENTS[agent]} (banditAlgorithm); regret from the environment's oracle. Drag the vertical line to pick a round: the bars count each arm's pulls up to it, the ink bar the arm pulled then.`}
    >
      <div className="grid grid-cols-1 gap-2 md:grid-cols-[3fr_2fr]">
        <ResponsiveChart
          aspect={1.8}
          build={buildCurves}
          overlay={
            <DraggableLine
              axis="x"
              value={round + 1}
              onChange={(v) => setPicked(Math.round(v) - 1)}
              min={1}
              max={run.actions.length}
              step={1}
              label="round"
            />
          }
        />
        <ResponsiveChart aspect={1.2} build={buildPulls} />
      </div>
    </FigureFrame>
  )
}
