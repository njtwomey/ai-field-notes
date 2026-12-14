import { useCallback, useEffect, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  useParams,
  usePlayback,
  useTokens,
  Select,
} from 'omai-render/react'
import { Generator } from 'omai-engine/random'
import { item } from 'omai-engine/tensor'

type Environment = 'cliff_walking' | 'frozen_lake' | 'taxi'

const ENVIRONMENT_OPTIONS: { value: Environment; label: string }[] = [
  { value: 'cliff_walking', label: 'Cliff Walking (4x12): SARSA vs Q-learning risk' },
  { value: 'frozen_lake', label: 'Frozen Lake (4x4): Stochastic slippery transitions' },
  { value: 'taxi', label: 'Taxi-v3 (5x5): Hierarchical state space (500 states)' },
]

/** Frames a move takes in playback, so a short episode still plays for at least a second. */
const FRAMES_PER_MOVE = 8

type PolicyMode = 'optimal_edge' | 'safe_path' | 'exploratory'

const POLICY_MODE_OPTIONS: { value: PolicyMode; label: string }[] = [
  { value: 'optimal_edge', label: 'Q-learning greedy path (edge-hugging / risk)' },
  { value: 'safe_path', label: 'SARSA conservative path (buffered safety)' },
  { value: 'exploratory', label: 'Epsilon-greedy exploratory walk' },
]

export function GridWorldsVisualizer() {
  const { values: state, set } = useParams({
    environment: 'cliff_walking' as Environment,
    policyMode: 'safe_path' as PolicyMode,
    stochasticity: 0.1,
  })

  const results = useMemo(() => {
    const rng = new Generator(33)
    const pathX: number[] = []
    const pathY: number[] = []
    const hazardX: number[] = []
    const hazardY: number[] = []

    let stateCount = 48
    let actionCount = 4
    let returnScore = 0
    let stepCount = 0
    let hazardFalls = 0

    if (state.environment === 'cliff_walking') {
      stateCount = 48 // 4 rows x 12 cols
      actionCount = 4 // Up, Down, Left, Right

      // Cliff is at y = 0, x = 1 to 10
      for (let x = 1; x <= 10; x++) {
        hazardX.push(x)
        hazardY.push(0)
      }

      let curX = 0
      let curY = 0
      pathX.push(curX)
      pathY.push(curY)

      if (state.policyMode === 'optimal_edge') {
        // Optimal greedy hugs y = 1 right above the cliff
        // Start (0, 0) -> Up (0, 1) -> Right 11 times -> Down (11, 0)
        // Optimal greedy hugs y = 1 right above the cliff
        // Start (0, 0) -> Up (0, 1) -> Right 11 times -> Down (11, 0)
        const waypoints = [
          [0, 1],
          [1, 1],
          [2, 1],
          [3, 1],
          [4, 1],
          [5, 1],
          [6, 1],
          [7, 1],
          [8, 1],
          [9, 1],
          [10, 1],
          [11, 1],
          [11, 0],
        ]
        for (const [wx, wy] of waypoints) {
          stepCount++
          returnScore -= 1
          let actualX = wx
          let actualY = wy
          // Stochastic slip check
          if (item(rng.normal([], 0, 1)) < state.stochasticity * 2 - 1 && wy === 1 && wx > 0 && wx < 11) {
            actualY = 0 // Slipped into cliff!
            returnScore -= 100
            hazardFalls++
          }
          pathX.push(actualX)
          pathY.push(actualY)
          if (actualY === 0 && actualX > 0 && actualX < 11) {
            // Reset to start on cliff fall
            // Reset to start on cliff fall
            pathX.push(0)
            pathY.push(0)
          }
        }
      } else if (state.policyMode === 'safe_path') {
        // SARSA safe path walks along top row y = 3
        // SARSA safe path walks along top row y = 3
        const waypoints = [
          [0, 1],
          [0, 2],
          [0, 3],
          [1, 3],
          [2, 3],
          [3, 3],
          [4, 3],
          [5, 3],
          [6, 3],
          [7, 3],
          [8, 3],
          [9, 3],
          [10, 3],
          [11, 3],
          [11, 2],
          [11, 1],
          [11, 0],
        ]
        for (const [wx, wy] of waypoints) {
          stepCount++
          returnScore -= 1
          pathX.push(wx)
          pathY.push(wy)
        }
      } else {
        // Exploratory walk
        // Exploratory walk
        for (let s = 0; s < 25; s++) {
          stepCount++
          returnScore -= 1
          curX = Math.max(0, Math.min(11, curX + Math.round(item(rng.normal([], 0.4, 0.8)))))
          curY = Math.max(0, Math.min(3, curY + Math.round(item(rng.normal([], 0.2, 0.7)))))
          if (curY === 0 && curX > 0 && curX < 11) {
            returnScore -= 100
            hazardFalls++
            curX = 0
            curY = 0
          }
          pathX.push(curX)
          pathY.push(curY)
          if (curX === 11 && curY === 0) break
        }
      }
    } else if (state.environment === 'frozen_lake') {
      stateCount = 16 // 4x4
      actionCount = 4
      // Holes at (1, 1), (3, 1), (3, 2), (0, 3)
      hazardX.push(1, 3, 3, 0)
      hazardY.push(1, 1, 2, 3)

      const waypoints = [
        [0, 0],
        [1, 0],
        [2, 0],
        [2, 1],
        [2, 2],
        [2, 3],
        [3, 3],
      ]
      for (const [wx, wy] of waypoints) {
        stepCount++
        pathX.push(wx)
        pathY.push(wy)
      }
      returnScore = pathX[pathX.length - 1] === 3 && pathY[pathY.length - 1] === 3 ? 1.0 : 0.0
    } else {
      // Taxi (5x5 grid with passenger pickup and dropoff)
      // Taxi (5x5 grid with passenger pickup and dropoff)
      stateCount = 500 // 25 locations x 5 passenger locations x 4 destinations
      actionCount = 6 // South, North, East, West, Pickup, Dropoff
      // Obstacle walls represented as hazards
      hazardX.push(1.5, 1.5, 3.5, 3.5)
      hazardY.push(1, 2, 3, 4)

      const taxiPath = [
        [0, 0],
        [0, 1],
        [0, 2],
        [1, 2],
        [2, 2],
        [3, 2],
        [4, 2],
        [4, 3],
        [4, 4],
      ]
      for (const [tx, ty] of taxiPath) {
        stepCount++
        returnScore -= 1
        pathX.push(tx)
        pathY.push(ty)
      }
      returnScore += 20 // Successful delivery reward
    }

    return {
      pathX,
      pathY,
      hazardX,
      hazardY,
      stateCount,
      actionCount,
      stepCount,
      returnScore,
      hazardFalls,
    }
  }, [state.environment, state.policyMode, state.stochasticity])

  const xDomain = state.environment === 'cliff_walking' ? 12 : state.environment === 'frozen_lake' ? 4 : 5
  const yDomain = state.environment === 'cliff_walking' ? 4 : state.environment === 'frozen_lake' ? 4 : 5

  const moves = results.pathX.length - 1
  const frames = Math.max(60, moves * FRAMES_PER_MOVE + 1)
  const playback = usePlayback(frames, { fps: 60 })
  const { pause, seek } = playback
  // A new episode opens at its start.
  useEffect(() => {
    pause()
    seek(0)
  }, [results, pause, seek])
  const moveAt = (f: number) => Math.min((f / (frames - 1)) * moves, moves)
  const u = moveAt(playback.frame)
  const k = Math.floor(u)
  const agent: [number, number] =
    k < moves
      ? [
          results.pathX[k] + (u - k) * (results.pathX[k + 1] - results.pathX[k]),
          results.pathY[k] + (u - k) * (results.pathY[k + 1] - results.pathY[k]),
        ]
      : [results.pathX[moves], results.pathY[moves]]
  const walked = {
    x: [...results.pathX.slice(0, k + 1), agent[0]],
    y: [...results.pathY.slice(0, k + 1), agent[1]],
  }

  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([
            { name: 'hazard / cliff barrier cells', x: results.hazardX, y: results.hazardY, colour: t.tab1, size: 7 },
          ]),
          lines([
            { name: 'whole episode', x: results.pathX, y: results.pathY, colour: t.tab0, width: 2.5, opacity: 0.25 },
            { name: 'agent policy trajectory', x: walked.x, y: walked.y, colour: t.tab0, width: 2.5 },
          ]),
          points([
            {
              name: 'visited state coordinates',
              x: results.pathX.slice(0, k + 1),
              y: results.pathY.slice(0, k + 1),
              colour: t.tab0,
              size: 4,
            },
            { name: 'agent', x: [agent[0]], y: [agent[1]], colour: t.fg, symbol: 'diamond', size: 9 },
          ]),
        ],
        {
          figure: fig,
          title: 'Grid map, hazard locations, and agent trajectory',
          x: { label: 'discrete grid column coordinate X', limits: [-0.5, xDomain - 0.5] },
          y: { label: 'discrete grid row coordinate Y', limits: [-0.5, yDomain - 0.5] },
        },
      ),
    [results, walked, agent, k, xDomain, yDomain, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      playback={playback}
      title="Discrete grid worlds: state cardinality, stochastic transitions, and path risk"
      caption="A grid map with hazard cells (orange) and one episode's path (blue), for three environments chosen with the selector, from illustrative paths. In Cliff Walking (4 × 12) the cliff lines the bottom row between start and goal. The path that Q-learning learns hugs the cliff edge and reaches the goal in 13 steps, but a step along the edge can slip into the cliff, which costs $-100$ and returns the agent to the start. The path that SARSA learns, which accounts for its own exploration, goes round by the top row in 17 steps and never falls; an $\epsilon$-greedy walk wanders over the grid. The policy and slip settings apply to Cliff Walking only; Frozen Lake and Taxi show one fixed path. Play to watch the agent (ink diamond) walk the episode, with the whole path faint."
      controls={
        <>
          <Select
            label="discrete grid environment"
            value={state.environment}
            options={ENVIRONMENT_OPTIONS}
            onChange={(v) => set({ environment: v })}
          />
          <Select
            label="agent policy"
            value={state.policyMode}
            options={POLICY_MODE_OPTIONS}
            onChange={(v) => set({ policyMode: v })}
          />
          <NumberField
            label="transition slip probability"
            value={state.stochasticity}
            onChange={(v) => set({ stochasticity: v })}
            min={0.0}
            max={0.4}
            step={0.05}
          />
          <div className="w-full">
            <Player controller={playback} stamp={(f) => `move ${Math.floor(moveAt(f))} of ${moves}`} />
          </div>
        </>
      }
      readouts={[
        { label: 'state space cardinality |S|', value: `${results.stateCount} states` },
        { label: 'action space cardinality |A|', value: `${results.actionCount} actions` },
        { label: 'episode trajectory steps', value: `${results.stepCount} steps` },
        { label: 'cumulative episode return', value: results.returnScore.toFixed(0) },
        {
          label: 'cliff-fall / penalty events',
          value: results.hazardFalls > 0 ? `${results.hazardFalls} falls (-100 penalty)` : 'Zero falls (Safe)',
        },
      ]}
    >
      <ResponsiveChart aspect={2} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
