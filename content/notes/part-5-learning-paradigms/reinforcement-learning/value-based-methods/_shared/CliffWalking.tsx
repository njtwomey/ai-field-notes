import { useCallback, useMemo, useState } from 'react'
import { qLearning, sarsa, type TabularOptions } from 'omai-engine/agents'
import { cliffWalking } from 'omai-engine/environments'
import { make, trainAgent, type Agent } from 'omai-engine/rl'
import { nullTracer } from 'omai-engine/trace'
import { cliffWalkingWorld, policyPath } from 'omai-engine/worlds'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { worldView } from 'omai-render/gym'
import { FigureFrame, NumberField, ResponsiveChart, SceneView, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Button } from '@/components/ui/button'

const EPISODES = 500
const RUNS = 10
const SMOOTH = 10
/** Guards against an early episode wandering for ever; far above any learned episode's length. */
const MAX_STEPS = 2000
const CLIFF = make(cliffWalking, {}, { maxEpisodeSteps: MAX_STEPS })
const WORLD = cliffWalkingWorld().world
const { cols: WIDTH } = WORLD.topology as { cols: number; rows: number }
const START = WORLD.starts[0]
const GOAL = WORLD.goals[0]
/** omai numbers the cells row by row from the top (row · width + column); the moves N, E, S and W, in worldView's order. */
const MOVES = [-WIDTH, 1, WIDTH, -1]

/** A route as a policy for worldView: on each cell of the route a one-hot row for the move to the next cell, else zeros. */
function routeArrows(route: readonly number[]): number[][] {
  const rows = Array.from({ length: WORLD.n }, () => [0, 0, 0, 0])
  route.slice(0, -1).forEach((c, i) => {
    const a = MOVES.indexOf(route[i + 1] - c)
    if (a >= 0) rows[c][a] = 1
  })
  return rows
}
const EPISODE_AXIS = Array.from({ length: EPISODES }, (_, i) => i + 1)

const mean = (xs: ArrayLike<number>) => Array.from(xs).reduce((a, b) => a + b, 0) / xs.length

/** Moving average over the previous SMOOTH episodes, so the curves show trends rather than single falls. */
const smooth = (xs: number[]) => xs.map((_, i) => mean(xs.slice(Math.max(0, i - SMOOTH + 1), i + 1)))

type Run = { returns: readonly number[]; route: number[] }

/**
 * One training run (omai `trainAgent`) and the greedy route from the start under the learnt Q (omai `policyPath`: it
 * stops at the goal, at a blocked move, on the cliff or before a cell it has visited), in omai's cell indices.
 */
function trainRun<G>(agent: Agent<G, number, number>, seed: number): Run {
  const run = trainAgent(CLIFF, agent, { episodes: EPISODES, seed, checkpoints: false, tracer: nullTracer })
  const policy = Array.from({ length: WORLD.n }, (_, c) => agent.greedy(run.agent, c))
  return { returns: run.returns, route: policyPath(WORLD, policy, START) }
}

type Settings = { eps: number; alpha: number }
type Options = TabularOptions<number>

/** Both methods act and bootstrap with γ = 1, the cliff's own discount. */
const METHODS = [
  { label: 'Q-learning', tone: 'tab0', run: (o: Options, seed: number) => trainRun(qLearning(CLIFF, o), seed) },
  { label: 'SARSA', tone: 'tab1', run: (o: Options, seed: number) => trainRun(sarsa(CLIFF, o), seed) },
] as const

/** Ten training runs of each method, averaged per episode, with the first greedy route that arrives. */
function compare({ eps, alpha }: Settings) {
  return METHODS.map(({ run }) => {
    const runs = Array.from({ length: RUNS }, (_, i) => run({ epsilon: eps, alpha, gamma: 1 }, 101 + i))
    const perEpisode = EPISODE_AXIS.map((_, e) => mean(runs.map((r) => r.returns[e])))
    // With a constant step size the values keep fluctuating, and in a few runs the greedy route bumps into the top
    // wall on the way. Show the first run whose greedy route reaches the goal.
    const routes = runs.map((r) => r.route)
    const reaching = routes.filter((p) => p.at(-1) === GOAL)
    return {
      perEpisode,
      route: reaching[0] ?? routes[0],
      reaching: reaching.length,
      late: mean(perEpisode.slice(-100)),
    }
  })
}

/**
 * Q-learning against SARSA on cliff walking (omai `cliffWalking`, `qLearning`, `sarsa`): the greedy
 * route each has learnt, drawn on the shared `GridView`, and the reward each collects per episode while it learns with
 * ε-greedy exploration. Nothing trains until Train is pressed.
 */
export function CliffWalking() {
  const t = useTokens()
  const { values: state, set } = useParams({ eps: 0.1, alpha: 0.5 })
  const [trained, setTrained] = useState<Settings | null>(null)
  const stale = trained !== null && (trained.eps !== state.eps || trained.alpha !== state.alpha)
  const results = useMemo(() => (trained ? compare(trained) : null), [trained])
  const colourOf = useCallback((i: number) => (i === 0 ? t.tab0 : t.tab1), [t])

  const scenes = useMemo(
    () =>
      METHODS.map((_, i) => {
        const route = results?.[i].route
        return worldView(WORLD, route ? { path: route, policy: routeArrows(route) } : {})
      }),
    [results],
  )

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        results
          ? [
              lines(
                METHODS.map(({ label }, i) => ({
                  name: label,
                  x: EPISODE_AXIS,
                  y: smooth(results[i].perEpisode),
                  colour: colourOf(i),
                })),
              ),
            ]
          : [],
        {
          figure: fig,
          x: { label: 'episode', limits: [1, EPISODES] },
          y: { label: 'reward per episode', limits: [-100, 0] },
        },
      ),
    [results, colourOf],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Cliff walking: Q-learning against SARSA"
      caption="Both agents act $\\varepsilon$-greedily and learn with step size $\\alpha$; every step pays −1 and a step into the cliff pays −100 and returns the agent to the start. Top: the greedy route each has learnt after 500 episodes, as move arrows from the start (bottom left) to the goal (bottom right), from the first of 10 runs whose greedy route reaches the goal; the cliff is the row between them. Q-learning learns the values of the greedy policy, so its route runs along the cliff edge, the shortest route. SARSA learns the values of the $\\varepsilon$-greedy policy it actually follows, for which the edge is dangerous, so its route keeps a margin. Bottom: reward per episode during learning, averaged over 10 runs and smoothed over 10 episodes. While exploration continues, SARSA collects more reward than Q-learning, whose occasional random step off the edge costs 100. At $\\varepsilon = 0$ both follow their greedy routes and the difference disappears. Press Train to run both methods."
      controls={
        <>
          <NumberField
            label="exploration $\varepsilon$"
            value={state.eps}
            onChange={(v) => set({ eps: v })}
            min={0}
            max={0.3}
            step={0.01}
          />
          <NumberField
            label="step size $\alpha$"
            value={state.alpha}
            onChange={(v) => set({ alpha: v })}
            min={0.1}
            max={1}
            step={0.05}
          />
          <div className="flex flex-wrap items-center gap-3">
            <Button
              size="sm"
              variant={!trained || stale ? 'default' : 'outline'}
              onClick={() => setTrained({ eps: state.eps, alpha: state.alpha })}
            >
              {trained ? 'Retrain' : 'Train'}
            </Button>
            <span className={`text-sm ${!trained || stale ? 'text-foreground' : 'text-muted-foreground'}`}>
              {!trained
                ? 'Not trained yet: choose ε and α, then press Train.'
                : stale
                  ? 'Settings changed since this run: press Retrain to train with them.'
                  : `${RUNS} runs of ${EPISODES} episodes per method`}
            </span>
          </div>
        </>
      }
      readouts={METHODS.map(({ label }, i) => ({
        label: `${label}: greedy route length, runs reaching the goal, mean reward (last 100 episodes)`,
        value: results
          ? `${results[i].route.at(-1) === GOAL ? results[i].route.length - 1 : '–'}, ${results[i].reaching} of ${RUNS}, ${formatNumber(results[i].late)}`
          : '–',
      }))}
    >
      <div className="flex flex-col gap-3">
        {METHODS.map(({ label, tone }, i) => (
          <figure key={label} className="flex flex-col gap-1">
            <figcaption className="text-sm text-muted-foreground">{`${label}: greedy route`}</figcaption>
            <div role="img" aria-label={`Cliff-walking grid with the greedy route learnt by ${label}`}>
              <SceneView
                scene={scenes[i]}
                tones={{ path: tone, policy: tone }}
                className="mx-auto h-auto w-full max-w-2xl"
              />
            </div>
          </figure>
        ))}
        <ResponsiveChart aspect={720 / 280} narrowAspect={1.4} build={build} />
      </div>
    </FigureFrame>
  )
}
