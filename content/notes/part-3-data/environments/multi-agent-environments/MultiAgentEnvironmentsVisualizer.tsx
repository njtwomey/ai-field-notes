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
import { Generator, keyFromPath } from 'omai-engine/random'
import { item } from 'omai-engine/tensor'

/** Steps in an episode, and playback frames per step. */
const T = 50
const FRAMES_PER_STEP = 4
const FRAMES = T * FRAMES_PER_STEP + 1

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
    const rng = new Generator(keyFromPath(66))
    const noise = (sd: number) => item(rng.normal([], 0, sd))
    const spread = state.scenario === 'cooperative_spread'
    const ctde = state.coordinationRegime === 'centralized_ctde'
    const penalty = state.collisionPenalty

    // Landmarks (cooperative navigation) and the three agents' starting points
    const landmarkX = [-1.5, 0.0, 1.5]
    const landmarkY = [1.2, -1.0, 1.2]
    const cur = [
      [-1.8, -1.5],
      [0.0, -1.8],
      [1.8, -1.5],
    ]
    const paths = cur.map(([x, y]) => ({ x: [x], y: [y] }))
    // The prey (predator-prey) wanders by a seeded random walk from near the centre
    const prey = [0.0, 0.1]
    const preyX = [prey[0]]
    const preyY = [prey[1]]

    /** Move p towards a target by at most v. */
    const towards = (p: number[], tx: number, ty: number, v: number) => {
      const dx = tx - p[0]
      const dy = ty - p[1]
      const d = Math.hypot(dx, dy)
      if (d < 1e-9) return
      const s = Math.min(v, d)
      p[0] += (s * dx) / d
      p[1] += (s * dy) / d
    }

    let collisions = 0
    let teamReward = 0
    let surrounded = 0

    for (let t = 0; t < T; t++) {
      if (spread) {
        // CTDE assigns agent i to landmark i; independent agents 1 and 2 both race for the central landmark
        const goal = ctde ? [0, 1, 2] : [1, 1, 2]
        cur.forEach((p, i) => {
          towards(p, landmarkX[goal[i]], landmarkY[goal[i]], 0.12)
          if (!ctde) {
            p[0] += noise(0.03)
            p[1] += noise(0.03)
          }
        })
      } else {
        prey[0] = Math.max(-2, Math.min(2, prey[0] + noise(0.05)))
        prey[1] = Math.max(-2, Math.min(2, prey[1] + noise(0.05)))
        if (ctde) {
          // A shared plan: each predator takes one side of the prey, on a ring that tightens over the episode
          const r = 0.9 - (0.55 * t) / T
          cur.forEach((p, i) => {
            const a = Math.PI / 2 + (2 * Math.PI * i) / 3
            towards(p, prey[0] + r * Math.cos(a), prey[1] + r * Math.sin(a), 0.09)
          })
        } else {
          // Each predator chases the prey on its own, slowly and noisily, from wherever it is
          cur.forEach((p) => {
            towards(p, prey[0], prey[1], 0.04)
            p[0] += noise(0.08)
            p[1] += noise(0.08)
          })
        }
      }

      // The collision penalty is learned as keeping apart: agents closer than 0.35 push away in proportion to it.
      // Pairs closer than 0.15 collide and cost the team the penalty.
      for (let i = 0; i < 3; i++) {
        for (let j = i + 1; j < 3; j++) {
          const dx = cur[j][0] - cur[i][0]
          const dy = cur[j][1] - cur[i][1]
          const d = Math.max(1e-6, Math.hypot(dx, dy))
          if (d < 0.35) {
            const push = 0.5 * penalty * (0.35 - d)
            cur[i][0] -= (push * dx) / d
            cur[i][1] -= (push * dy) / d
            cur[j][0] += (push * dx) / d
            cur[j][1] += (push * dy) / d
          }
          if (Math.hypot(cur[j][0] - cur[i][0], cur[j][1] - cur[i][1]) < 0.15) {
            collisions++
            teamReward -= penalty
          }
        }
      }

      if (spread) {
        // Multi-agent particle environment reward: minus each landmark's distance to its nearest agent
        teamReward -= landmarkX.reduce(
          (sum, lx, l) => sum + Math.min(...cur.map((p) => Math.hypot(p[0] - lx, p[1] - landmarkY[l]))),
          0,
        )
      } else {
        // +10 for each step the prey is surrounded: inside the predators' triangle, every predator within 1
        const side = (a: number[], b: number[]) => (b[0] - a[0]) * (prey[1] - a[1]) - (b[1] - a[1]) * (prey[0] - a[0])
        const s0 = side(cur[0], cur[1])
        const s1 = side(cur[1], cur[2])
        const s2 = side(cur[2], cur[0])
        const inside = (s0 > 0 && s1 > 0 && s2 > 0) || (s0 < 0 && s1 < 0 && s2 < 0)
        if (inside && cur.every((p) => Math.hypot(p[0] - prey[0], p[1] - prey[1]) < 1)) {
          surrounded++
          teamReward += 10
        }
      }

      cur.forEach((p, i) => {
        paths[i].x.push(p[0])
        paths[i].y.push(p[1])
      })
      preyX.push(prey[0])
      preyY.push(prey[1])
    }

    return {
      landmarkX,
      landmarkY,
      preyX,
      preyY,
      a0X: paths[0].x,
      a0Y: paths[0].y,
      a1X: paths[1].x,
      a1Y: paths[1].y,
      a2X: paths[2].x,
      a2Y: paths[2].y,
      collisions,
      surrounded,
      teamReward,
    }
  }, [state.scenario, state.coordinationRegime, state.collisionPenalty])

  const playback = usePlayback(FRAMES, { fps: 60 })
  const { pause, seek } = playback
  // A new episode opens at step 0.
  useEffect(() => {
    pause()
    seek(0)
  }, [results, pause, seek])
  const u = Math.min(playback.frame / FRAMES_PER_STEP, T)
  const k = Math.floor(u)
  /** One agent's path up to the current moment, ending at its interpolated position. */
  const upTo = (xs: number[], ys: number[]) => {
    const x = k < T ? xs[k] + (u - k) * (xs[k + 1] - xs[k]) : xs[T]
    const y = k < T ? ys[k] + (u - k) * (ys[k + 1] - ys[k]) : ys[T]
    return { x: [...xs.slice(0, k + 1), x], y: [...ys.slice(0, k + 1), y] }
  }
  const walked = [upTo(results.a0X, results.a0Y), upTo(results.a1X, results.a1Y), upTo(results.a2X, results.a2Y)]
  const preyWalked = upTo(results.preyX, results.preyY)
  const isSpread = state.scenario === 'cooperative_spread'

  const t = useTokens()
  const build = useCallback(
    (fig: Figure) => {
      const colours = [t.tab0, t.tab1, t.tab3]
      const names = ['agent 1 (blue)', 'agent 2 (orange)', 'agent 3 (amber)']
      const whole = [
        [results.a0X, results.a0Y],
        [results.a1X, results.a1Y],
        [results.a2X, results.a2Y],
      ]
      return cartesian(
        [
          ...(isSpread
            ? [
                points([
                  {
                    name: 'target landmark locations (goals)',
                    x: results.landmarkX,
                    y: results.landmarkY,
                    colour: t.tab2,
                    size: 8,
                  },
                ]),
              ]
            : [
                lines([{ name: 'prey path', x: preyWalked.x, y: preyWalked.y, colour: t.tab2, width: 1.5 }]),
                points([
                  {
                    name: 'prey',
                    x: [preyWalked.x[preyWalked.x.length - 1]],
                    y: [preyWalked.y[preyWalked.y.length - 1]],
                    colour: t.tab2,
                    size: 9,
                  },
                ]),
              ]),
          lines([
            ...whole.map(([x, y], i) => ({
              name: `${names[i]} whole path`,
              x,
              y,
              colour: colours[i],
              width: 2,
              opacity: 0.25,
            })),
            ...walked.map((w, i) => ({ name: `${names[i]} trajectory`, x: w.x, y: w.y, colour: colours[i], width: 2 })),
          ]),
          points(
            walked.map((w, i) => ({
              name: `${names[i]} position`,
              x: [w.x[w.x.length - 1]],
              y: [w.y[w.y.length - 1]],
              colour: colours[i],
              size: 8,
            })),
          ),
        ],
        {
          figure: fig,
          title: 'Agent trajectories and landmark destinations in 2D space',
          x: { label: 'multi-agent continuous 2D arena space', limits: [-2.5, 2.5] },
          y: { label: 'multi-agent continuous 2D arena space', limits: [-2.5, 2.5] },
        },
      )
    },
    [results, walked, preyWalked, isSpread, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      playback={playback}
      title="Multi-agent reinforcement learning: decentralized execution, credit assignment, and collision avoidance"
      caption="Paths of three agents (blue, orange, amber) in a two-dimensional arena over 50 steps, each agent's position a dot in its colour, from illustrative motion rules; the selectors choose the task and the training regime. In cooperative navigation each of three landmarks (green) should be covered by one agent, and the team's reward each step is minus each landmark's distance to its nearest agent. Trained with centralised training and decentralised execution (CTDE), each agent heads to its own landmark. As independent learners (IQL), each agent treats the others as part of the environment: two agents head for the same landmark and a landmark is left uncovered. In predator-prey the prey (green) wanders at random; CTDE predators take one side each on a tightening ring around it, while independent predators chase it noisily, and the team earns 10 for each step the prey is surrounded. Agents closer than 0.15 collide and cost the team the collision penalty; the agents keep apart in proportion to it, so in independent cooperative navigation a penalty of 0.5 or more stops the collisions but not the crowding. Play to watch the agents move together step by step, with their whole paths faint."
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
          <div className="w-full">
            <Player
              controller={playback}
              stamp={(f) => `step ${Math.min(Math.floor(f / FRAMES_PER_STEP), T)} of ${T}`}
            />
          </div>
        </>
      }
      readouts={[
        { label: 'team episodic return', value: results.teamReward.toFixed(1) },
        { label: 'collision count', value: `${results.collisions} collisions` },
        ...(isSpread ? [] : [{ label: 'steps with the prey surrounded', value: `${results.surrounded} of ${T}` }]),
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
