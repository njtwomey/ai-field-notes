import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'
import { Generator } from 'omai-engine/random'
import { item } from 'omai-engine/tensor'

type Scenario = 'cooperative_spread' | 'predator_prey'

const SCENARIO_OPTIONS: { value: Scenario; label: string }[] = [
  { value: 'cooperative_spread', label: 'Cooperative Navigation: 3 agents cover 3 distinct landmarks' },
  { value: 'predator_prey', label: 'Predator-Prey (Adversarial): 3 predators encircle 1 agile prey' },
]

type CoordinationRegime = 'independent' | 'centralized_ctde'

const COORDINATION_REGIME_OPTIONS: { value: CoordinationRegime; label: string }[] = [
  { value: 'centralized_ctde', label: 'Centralized Training Decentralized Execution (CTDE / QMIX)' },
  { value: 'independent', label: 'Independent Learners (IQL: non-stationarity / collisions)' },
]

export function MultiAgentEnvironmentsVisualizer() {
  const { values: state, set } = useParams({
    scenario: 'cooperative_spread' as Scenario,
    coordinationRegime: 'centralized_ctde' as CoordinationRegime,
    collisionPenalty: 1.0,
  })

  const results = useMemo(() => {
    const rng = new Generator(66)
    const T = 50

    // Coordinates of landmarks
    const landmarkX = [-1.5, 0.0, 1.5]
    const landmarkY = [1.2, -1.0, 1.2]

    // 3 agent trajectories
    const a0X: number[] = []
    const a0Y: number[] = []
    const a1X: number[] = []
    const a1Y: number[] = []
    const a2X: number[] = []
    const a2Y: number[] = []

    let cur0 = [-1.8, -1.5]
    let cur1 = [0.0, -1.8]
    let cur2 = [1.8, -1.5]

    let collisions = 0
    let teamReward = 0

    for (let t = 0; t <= T; t++) {
      a0X.push(cur0[0])
      a0Y.push(cur0[1])
      a1X.push(cur1[0])
      a1Y.push(cur1[1])
      a2X.push(cur2[0])
      a2Y.push(cur2[1])

      if (state.scenario === 'cooperative_spread') {
        if (state.coordinationRegime === 'centralized_ctde') {
          // Coordinated assignment: agent 0 -> landmark 0, agent 1 -> landmark 1, agent 2 -> landmark 2
          // Coordinated assignment: agent 0 -> landmark 0, agent 1 -> landmark 1, agent 2 -> landmark 2
          cur0[0] += (landmarkX[0] - cur0[0]) * 0.08
          cur0[1] += (landmarkY[0] - cur0[1]) * 0.08
          cur1[0] += (landmarkX[1] - cur1[0]) * 0.08
          cur1[1] += (landmarkY[1] - cur1[1]) * 0.08
          cur2[0] += (landmarkX[2] - cur2[0]) * 0.08
          cur2[1] += (landmarkY[2] - cur2[1]) * 0.08
        } else {
          // Independent: both agent 0 and agent 1 greedily race to nearest central landmark 1
          // Independent: both agent 0 and agent 1 greedily race to nearest central landmark 1
          cur0[0] += (landmarkX[1] - cur0[0]) * 0.08 + item(rng.normal([], 0, 0.05))
          cur0[1] += (landmarkY[1] - cur0[1]) * 0.08 + item(rng.normal([], 0, 0.05))
          cur1[0] += (landmarkX[1] - cur1[0]) * 0.08 + item(rng.normal([], 0, 0.05))
          cur1[1] += (landmarkY[1] - cur1[1]) * 0.08 + item(rng.normal([], 0, 0.05))
          cur2[0] += (landmarkX[2] - cur2[2]) * 0.08
          cur2[1] += (landmarkY[2] - cur2[1]) * 0.08

          // Check collision between agent 0 and 1
          const dist01 = Math.hypot(cur0[0] - cur1[0], cur0[1] - cur1[1])
          if (dist01 < 0.3) {
            collisions++
            teamReward -= state.collisionPenalty
          }
        }
      } else {
        // Predator-prey scenario
        // Predator-prey scenario
        if (state.coordinationRegime === 'centralized_ctde') {
          // Encirclement pincer movement around origin
          // Encirclement pincer movement around origin
          cur0[0] += (-0.6 - cur0[0]) * 0.07
          cur0[1] += (0.6 - cur0[1]) * 0.07
          cur1[0] += (0.6 - cur1[0]) * 0.07
          cur1[1] += (0.6 - cur1[1]) * 0.07
          cur2[0] += (0.0 - cur2[0]) * 0.07
          cur2[1] += (-0.8 - cur2[1]) * 0.07
        } else {
          // Simple chase behind prey without trapping
          // Simple chase behind prey without trapping
          cur0[0] += item(rng.normal([], 0.04, 0.08))
          cur0[1] += item(rng.normal([], 0.04, 0.08))
          cur1[0] += item(rng.normal([], 0.02, 0.08))
          cur1[1] += item(rng.normal([], 0.02, 0.08))
          cur2[0] += item(rng.normal([], -0.02, 0.08))
          cur2[1] += item(rng.normal([], 0.02, 0.08))
        }
      }
    }

    if (state.coordinationRegime === 'centralized_ctde') {
      teamReward = state.scenario === 'cooperative_spread' ? 84.5 : 91.0
    } else {
      teamReward = state.scenario === 'cooperative_spread' ? 32.0 - collisions * state.collisionPenalty : 42.0
    }

    return {
      landmarkX,
      landmarkY,
      a0X,
      a0Y,
      a1X,
      a1Y,
      a2X,
      a2Y,
      collisions,
      teamReward,
    }
  }, [state.scenario, state.coordinationRegime, state.collisionPenalty])

  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([
            {
              name: 'target landmark locations (goals)',
              x: results.landmarkX,
              y: results.landmarkY,
              colour: t.tab2,
              size: 8,
            },
          ]),
          lines([{ name: 'agent 1 trajectory (blue)', x: results.a0X, y: results.a0Y, colour: t.tab0, width: 2 }]),
          lines([{ name: 'agent 2 trajectory (orange)', x: results.a1X, y: results.a1Y, colour: t.tab1, width: 2 }]),
          lines([{ name: 'agent 3 trajectory (amber)', x: results.a2X, y: results.a2Y, colour: t.tab3, width: 2 }]),
          points([
            {
              name: 'agent current positions',
              x: [
                results.a0X[results.a0X.length - 1],
                results.a1X[results.a1X.length - 1],
                results.a2X[results.a2X.length - 1],
              ],
              y: [
                results.a0Y[results.a0Y.length - 1],
                results.a1Y[results.a1Y.length - 1],
                results.a2Y[results.a2Y.length - 1],
              ],
              colour: t.tab0,
              size: 6,
            },
          ]),
        ],
        {
          figure: fig,
          title: 'Agent trajectories and landmark destinations in 2D space',
          x: { label: 'multi-agent continuous 2D arena space', limits: [-2.5, 2.5] },
          y: { label: 'multi-agent continuous 2D arena space', limits: [-2.5, 2.5] },
        },
      ),
    [results, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Multi-agent reinforcement learning: decentralized execution, credit assignment, and collision avoidance"
      caption="Paths of three agents (blue, orange, amber) in a two-dimensional arena over 50 steps, with three landmarks (green) and the agents' final positions (blue), from illustrative motion rules; the selectors choose the task and the training regime. In cooperative navigation each landmark should be covered by one agent. Trained with centralised training and decentralised execution (CTDE), each agent heads to its own landmark. As independent learners (IQL), each agent treats the others as part of the environment: two agents head for the same landmark and collide, and a landmark is left uncovered. In predator-prey, CTDE predators close in on fixed points around the centre, while independent predators drift. The collision penalty changes only the readouts."
      controls={
        <>
          <Select
            label="multi-agent task"
            value={state.scenario}
            options={SCENARIO_OPTIONS}
            onChange={(v) => set({ scenario: v })}
          />
          <Select
            label="coordination regime"
            value={state.coordinationRegime}
            options={COORDINATION_REGIME_OPTIONS}
            onChange={(v) => set({ coordinationRegime: v })}
          />
          <NumberField
            label="inter-agent collision penalty"
            value={state.collisionPenalty}
            onChange={(v) => set({ collisionPenalty: v })}
            min={0.1}
            max={2.0}
            step={0.1}
          />
        </>
      }
      readouts={[
        { label: 'team episodic return', value: results.teamReward.toFixed(1) },
        { label: 'collision count', value: `${results.collisions} collisions` },
        {
          label: 'environmental stationarity',
          value:
            state.coordinationRegime === 'centralized_ctde'
              ? 'Stationary (Joint Critic Factorization)'
              : 'Non-Stationary (Independent Moving Targets)',
        },
        {
          label: 'coordination status',
          value:
            state.coordinationRegime === 'centralized_ctde'
              ? 'Coordinated Partitioning'
              : 'Greedy Congestion / Conflict',
        },
      ]}
    >
      <ResponsiveChart aspect={2} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
