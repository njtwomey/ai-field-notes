/**
 * Reinforcement-learning specimens on omai-engine: value iteration and policy iteration on grid worlds
 * (`valueIterationAlgorithm`, `policyIterationAlgorithm` on `mdpFromEnv` of `makeGridWorld` and `frozenLake`), and
 * Q-learning against SARSA on the cliff (`trainingAlgorithm` of `qLearning` and `sarsa` on `cliffWalking`). The
 * grids are omai `worlds` drawn by omai-render's `worldView`.
 */
import { useCallback, useEffect, useMemo, useState } from 'react'
import { qLearning, sarsa } from 'omai-engine/agents'
import { cliffWalking, frozenLake, makeGridWorld } from 'omai-engine/environments'
import { key } from 'omai-engine/random'
import {
  greedyPolicy,
  mdpFromEnv,
  policyIterationAlgorithm,
  qFromV,
  trainingAlgorithm,
  valueIterationAlgorithm,
  type Agent,
} from 'omai-engine/rl'
import type { Paint } from 'omai-engine/scene'
import { iterate } from 'omai-engine/trace'
import { aimaGridWorld, cliffWalkingWorld, frozenLakeWorld, policyPath, type World } from 'omai-engine/worlds'
import { cartesian, histogram, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { worldView } from 'omai-render/gym'
import {
  ControlPanel,
  DraggableLine,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  SceneView,
  useJob,
  usePlayback,
  useParams,
  useTokens,
  Choice,
  Select,
} from 'omai-render/react'
import { divergingRamp, interpolateColours, sequentialRamp, type Tokens } from 'omai-render/theme'
import { slot } from '@lab/kit/plot/data'

// ---------------------------------------------------------------------------------------------------------------------
// 1. Value iteration and policy iteration, sweep by sweep.

type WorldName = 'gridworld' | 'maze' | 'frozen'
const WORLDS: { value: WorldName; label: string }[] = [
  { value: 'gridworld', label: 'gridworld 4 × 3' },
  { value: 'maze', label: 'maze' },
  { value: 'frozen', label: 'FrozenLake 4 × 4 (slippery)' },
]
type Method = 'vi' | 'pi'
const METHODS: { value: Method; label: string }[] = [
  { value: 'vi', label: 'value iteration' },
  { value: 'pi', label: 'policy iteration' },
]

/** A text maze (`#` wall, `S` start, `G` the goal): goal +10, every move −1. */
const MAZE = ['S.#.......', '.##.####.#', '....#....#', '.##.#.##..', '..#...#..G']

/** The world to draw and the environment to plan in, from the same task. */
function planningWorld(world: WorldName, noise: number, stepReward: number) {
  if (world === 'frozen')
    return { world: frozenLakeWorld().world, env: frozenLake.create(), actions: ['W', 'S', 'E', 'N'] }
  // aifn's slip is the total sideways probability; omai's is each side's.
  const options =
    world === 'gridworld'
      ? { stepReward, slip: noise / 2 }
      : { map: MAZE, stepReward: -1, goalReward: 10, pitReward: -10, slip: noise / 2 }
  return { world: aimaGridWorld(options).world, env: makeGridWorld(options), actions: ['N', 'E', 'S', 'W'] }
}

interface PlanStep {
  readonly V: number[]
  readonly policy: number[]
  /** The Bellman residual (value iteration) or the actions changed (policy iteration). */
  readonly progress: number
}

export function PlanningSpecimen() {
  const t = useTokens()
  const { values, set } = useParams({
    world: 'gridworld' as WorldName,
    gamma: 0.9,
    noise: 0.2,
    stepReward: -0.04,
    method: 'vi' as Method,
  })
  const { world, gamma, noise, stepReward, method } = values
  const task = useMemo(() => planningWorld(world, noise, stepReward), [world, noise, stepReward])
  const run = useMemo((): PlanStep[] => {
    const mdp = mdpFromEnv(task.env, gamma)
    const rowsOf = (Q: number[][]) => greedyPolicy(Q)
    if (method === 'vi')
      return Array.from(iterate(valueIterationAlgorithm(mdp, { tol: 1e-8 }), { maxSteps: 400 }), ({ state }) => {
        const V = Array.from(state.V)
        return {
          V,
          policy: rowsOf(qFromV(mdp, V)),
          progress: Number.isFinite(state.delta) ? Math.max(state.delta, 1e-16) : 1,
        }
      })
    return Array.from(iterate(policyIterationAlgorithm(mdp), { maxSteps: 30 }), ({ state }) => ({
      V: [...state.V],
      policy: [...state.policy],
      progress: state.changed,
    }))
  }, [task, gamma, method])
  const pb = usePlayback(run.length, { fps: 4 })
  const { pause, seek } = pb
  useEffect(() => {
    pause()
    seek(0)
  }, [run, pause, seek])
  const at = Math.min(pb.frame, run.length - 1)
  const s = run[at]
  const start = useMemo(() => task.env.reset(key(0)).observation, [task])
  // A symmetric colour range about 0 from the final values, so the sign of V reads as its hue.
  const m = useMemo(() => Math.max(1e-9, ...run[run.length - 1].V.map(Math.abs)), [run])
  const scene = useMemo(() => {
    const ramp = divergingRamp('rdbu')
    return worldView(task.world, {
      cell: 48,
      values: s.V,
      valueStyle: {
        range: [-m, m],
        fill: (_v: number, n: number) => hex(interpolateColours(ramp, n)),
        maxOpacity: 0.7,
      },
      policy: s.policy,
      actions: task.actions,
    })
  }, [task, s, m])
  const progress = useMemo(() => ({ x: run.map((_, i) => i), y: run.map((r) => r.progress) }), [run])
  const buildProgress = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          method === 'vi'
            ? lines([{ name: 'Bellman residual', x: progress.x, y: progress.y, colour: slot(t, 2) }])
            : histogram(progress.x, {
                name: 'states whose action changed',
                bins: progress.x.flatMap((k) => [k - 0.3, k + 0.3]),
                weights: progress.y,
                colour: slot(t, 2),
                opacity: 0.85,
              }),
        ],
        {
          figure: fig,
          legend: false,
          x: { label: method === 'vi' ? 'sweep k' : 'iteration', limits: [0, Math.max(1, run.length - 1)] },
          y:
            method === 'vi'
              ? { label: 'max |TV − V|', scale: 'log' }
              : { label: 'changed', limits: [0, Math.max(1, ...progress.y) * 1.1] },
        },
      ),
    [progress, method, run, t],
  )
  const converged = run.length - 1 < (method === 'vi' ? 400 : 30)
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Planning on a grid: values and greedy policy per sweep"
      purpose="Value iteration spreads value outwards from the rewarding cells one step per sweep, and its greedy policy settles long before the values stop changing; policy iteration evaluates each policy exactly and needs only a handful of improvements."
      playback={pb}
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · world" columns={4}>
            <Select label="world" value={world} options={WORLDS} onChange={(w) => set({ world: w })} />
            <NumberField
              label="discount γ"
              value={gamma}
              onChange={(v) => set({ gamma: v })}
              min={0.5}
              max={0.99}
              step={0.01}
            />
            {world !== 'frozen' && (
              <NumberField
                label="slip probability"
                value={noise}
                onChange={(v) => set({ noise: v })}
                min={0}
                max={0.6}
                step={0.01}
              />
            )}
            {world === 'gridworld' && (
              <NumberField
                label="step reward"
                value={stepReward}
                onChange={(v) => set({ stepReward: v })}
                min={-1}
                max={0.1}
                step={0.01}
              />
            )}
          </ControlPanel>
          <ControlPanel title="2 · method">
            <Choice label="method" value={method} options={METHODS} onChange={(v) => set({ method: v })} />
          </ControlPanel>
          <Player
            controller={pb}
            stamp={(f) =>
              `${method === 'vi' ? 'sweep' : 'iteration'} ${Math.min(f, run.length - 1)} of ${run.length - 1}`
            }
          />
        </div>
      }
      readouts={[
        { label: 'V(start)', value: (s.V[start] ?? Number.NaN).toFixed(4) },
        {
          label: method === 'vi' ? 'residual' : 'changed',
          value: method === 'vi' ? s.progress.toExponential(2) : String(s.progress),
        },
        { label: 'stopped', value: `${converged ? 'converged' : 'step limit'} after ${run.length - 1}` },
      ]}
      caption="Play or drag the k line. omai valueIterationAlgorithm and policyIterationAlgorithm on mdpFromEnv of the AIMA grid world (exits +1 and −1), a text maze (goal +10, step −1) and FrozenLake; colour is V (blue positive, red negative), arrows the greedy policy. Right: the residual per sweep (it falls at least as fast as γᵏ) or the actions changed per improvement."
    >
      <div className="grid grid-cols-1 items-center gap-3 md:grid-cols-[1.4fr_1fr]">
        <SceneView scene={scene} style={{ width: '100%' }} />
        <ResponsiveChart
          aspect={1.1}
          build={buildProgress}
          overlay={
            <DraggableLine
              axis="x"
              value={at}
              onChange={(v) => seek(Math.max(0, Math.min(run.length - 1, Math.round(v))))}
              min={0}
              max={Math.max(1, run.length - 1)}
              step={1}
              label="k"
            />
          }
        />
      </div>
    </FigureFrame>
  )
}

// ---------------------------------------------------------------------------------------------------------------------
// 2. Q-learning against SARSA on the cliff.

const CLIFF = cliffWalking.create()
const CLIFF_WORLD: World = cliffWalkingWorld().world
const CLIFF_START = CLIFF.reset(key(0)).observation
const EPISODES = 500
const N_STATES = 48

interface TabularLearner {
  readonly Q: Float64Array
}
interface CliffRun {
  /** Q after each episode (index 0: before any). */
  readonly Q: Float64Array[]
  readonly returns: number[]
}

/** One method's 500 episodes, keeping Q at every episode's start; yields its progress. */
function* cliffRun(agent: Agent<TabularLearner, number, number>): Generator<number, CliffRun> {
  const alg = trainingAlgorithm(CLIFF, agent, { episodes: EPISODES, checkpoints: false })
  const Q: Float64Array[] = []
  let returns: readonly number[] = []
  let last = -1
  let n = 0
  for (const s of iterate(alg, { seed: 0, maxSteps: 1_000_000 })) {
    if (s.state.episode !== last) {
      last = s.state.episode
      Q.push(s.state.agent.Q)
    }
    returns = s.state.returns
    if (++n % 2000 === 0) yield s.state.episode / EPISODES
  }
  return { Q, returns: [...returns] }
}

function* cliffRuns(epsilon: number, alpha: number): Generator<number, { q: CliffRun; s: CliffRun }> {
  const opts = { epsilon, learningRate: alpha }
  const qi = cliffRun(qLearning(CLIFF, opts))
  let r = qi.next()
  while (!r.done) {
    yield r.value / 2
    r = qi.next()
  }
  const si = cliffRun(sarsa(CLIFF, opts))
  let r2 = si.next()
  while (!r2.done) {
    yield 0.5 + r2.value / 2
    r2 = si.next()
  }
  return { q: r.value, s: r2.value }
}

/** A greedy route's moves, or "loops" when it stops short of the goal. */
const routeLength = (path: readonly number[]) =>
  CLIFF_WORLD.goals.includes(path[path.length - 1]) ? path.length - 1 : 'loops'

function smooth(y: readonly number[], w = 20): number[] {
  return y.map((_, i) => {
    const lo = Math.max(0, i - w + 1)
    let s = 0
    for (let k = lo; k <= i; k++) s += y[k]
    return s / (i - lo + 1)
  })
}

function learnt(Q: Float64Array) {
  const rows = Array.from({ length: N_STATES }, (_, s) => Array.from(Q.subarray(s * 4, s * 4 + 4)))
  const policy = greedyPolicy(rows)
  return { policy, values: rows.map((r) => Math.max(...r)), path: policyPath(CLIFF_WORLD, policy, CLIFF_START) }
}

/** A ramp colour (interpolateColours gives #rrggbb) as a scene paint. */
const hex = (c: string): Paint => c as `#${string}`

/** A method's grid: max_a Q shaded on one sequential ramp, its greedy policy and route from the start. */
function cliffScene(t: Tokens, l: ReturnType<typeof learnt> | undefined, title: string) {
  const ramp = sequentialRamp('blues', t.mode)
  return worldView(CLIFF_WORLD, {
    cell: 40,
    ...(l
      ? {
          values: l.values,
          valueStyle: {
            range: [-20, 0],
            fill: (_v: number, n: number) => hex(interpolateColours(ramp, n)),
            maxOpacity: 0.55,
          },
          path: l.path,
          policy: l.policy,
        }
      : {}),
    agent: CLIFF_START,
    title,
  })
}

export function CliffSpecimen() {
  const t = useTokens()
  const { values, set } = useParams({ epsilon: 0.1, alpha: 0.5 })
  const { epsilon, alpha } = values
  const stages = useMemo(() => [{ name: 'training', run: () => cliffRuns(epsilon, alpha) }], [epsilon, alpha])
  const job = useJob<{ q: CliffRun; s: CliffRun }>({ stages, inputs: [stages] })
  const [runs, setRuns] = useState<{ q: CliffRun; s: CliffRun } | undefined>(undefined)
  if (job.phase === 'done' && job.result !== undefined && job.result !== runs) setRuns(job.result)
  const pb = usePlayback(EPISODES + 1, { fps: 60 })
  const { seek } = pb
  // The figure compares the routes the two methods have learned, which needs all 500 episodes: open at the end.
  const [opened, setOpened] = useState(false)
  useEffect(() => {
    if (!opened && runs) {
      seek(EPISODES)
      setOpened(true)
    }
  }, [opened, runs, seek])
  const e = Math.min(pb.frame, EPISODES)
  const ql = useMemo(() => (runs ? learnt(runs.q.Q[Math.min(e, runs.q.Q.length - 1)]) : undefined), [runs, e])
  const sl = useMemo(() => (runs ? learnt(runs.s.Q[Math.min(e, runs.s.Q.length - 1)]) : undefined), [runs, e])
  const curves = useMemo(
    () =>
      runs
        ? {
            q: { x: runs.q.returns.map((_, i) => i + 1), y: smooth(runs.q.returns) },
            s: { x: runs.s.returns.map((_, i) => i + 1), y: smooth(runs.s.returns) },
          }
        : undefined,
    [runs],
  )
  const qScene = useMemo(() => cliffScene(t, ql, 'Q-learning'), [ql, t])
  const sScene = useMemo(() => cliffScene(t, sl, 'SARSA'), [sl, t])
  const mean100 = (r: CliffRun | undefined) =>
    r ? (r.returns.slice(-100).reduce((a, b) => a + b, 0) / 100).toFixed(1) : '—'
  const buildCurves = useCallback(
    (fig: Figure) =>
      cartesian(
        curves
          ? [
              lines([
                { name: 'Q-learning', x: curves.q.x, y: curves.q.y, colour: slot(t, 0) },
                { name: 'SARSA', x: curves.s.x, y: curves.s.y, colour: slot(t, 1) },
              ]),
            ]
          : [],
        {
          figure: fig,
          x: { label: 'episode', limits: [0, EPISODES] },
          y: { label: 'reward per episode', limits: [-150, 0] },
        },
      ),
    [curves, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Q-learning against SARSA on the cliff"
      purpose="Q-learning learns the values of the greedy policy and so the shortest path along the cliff edge, but its ε-greedy behaviour falls off now and then; SARSA learns the values of the policy it follows and takes the safer route, earning more per episode while exploring."
      playback={pb}
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · learning" columns={2}>
            <NumberField
              label="exploration ε"
              value={epsilon}
              onChange={(v) => set({ epsilon: v })}
              min={0}
              max={1}
              step={0.05}
              ladder={[0.01, 0.05, 0.1, 0.2]}
            />
            <NumberField
              label="step size α"
              value={alpha}
              onChange={(v) => set({ alpha: v })}
              min={0.001}
              max={1}
              step={0.05}
              ladder={[0.05, 0.1, 0.5, 1]}
            />
          </ControlPanel>
          <Player controller={pb} stamp={(f) => `episode ${Math.min(f, EPISODES)} of ${EPISODES}`} />
        </div>
      }
      readouts={[
        { label: 'Q-learning path length', value: ql ? String(routeLength(ql.path)) : '—' },
        { label: 'SARSA path length', value: sl ? String(routeLength(sl.path)) : '—' },
        { label: 'Q-learning last 100 (mean)', value: mean100(runs?.q) },
        { label: 'SARSA last 100 (mean)', value: mean100(runs?.s) },
        ...(job.phase === 'running' ? [{ label: 'training', value: `${Math.round(job.progress * 100)} %` }] : []),
      ]}
      caption="Drag the episode line or play. omai trainingAlgorithm of qLearning and sarsa on cliffWalking (Sutton and Barto, Example 6.6), 500 episodes each from seed 0; the cliff is the bottom row between the start and the goal. Each grid shades max_a Q(s, a) and draws the method's greedy policy and its route from the start; a route that stops short of the goal loops. Bottom: reward per episode, a 20-episode moving average."
    >
      <div className="flex flex-col gap-2" style={{ opacity: job.phase === 'running' ? 0.6 : 1 }}>
        <SceneView scene={qScene} style={{ width: '100%' }} />
        <SceneView scene={sScene} style={{ width: '100%' }} />
        <ResponsiveChart
          aspect={720 / 200}
          narrowAspect={1.6}
          build={buildCurves}
          overlay={
            <DraggableLine
              axis="x"
              value={e}
              onChange={(v) => seek(Math.max(0, Math.min(EPISODES, Math.round(v))))}
              min={0}
              max={EPISODES}
              step={1}
              label="episode"
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
