import { useCallback, useEffect, useMemo, useState } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import { extentOf, type Figure, type Range, unionRange } from 'omai-render/figure'
import {
  Backdrop,
  DraggableLine,
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  onGrid,
  chain,
  Player,
  ResponsiveChart,
  useOverlay,
  useParams,
  usePlayback,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { policyIterationAlgorithm, qFromV, valueIterationAlgorithm } from 'omai-engine/rl'
import { iterate } from 'omai-engine/trace'
import { Button } from '@/components/ui/button'
import { gridAxes, gridLayers } from './grid-chart'
import { gridTask } from './grid-model'
import { greedyActions, omaiMdp, withTerminalValues } from './planning'

type Vec2 = [number, number]

const WIDTH = 7
const HEIGHT = 5
const MAX_SWEEPS = 120
const MAX_IMPROVEMENTS = 12
const START_WALLS: Vec2[] = [
  [3, 1],
  [3, 2],
  [3, 3],
]
const START_GOAL: Vec2 = [6, 4]
const START_TRAP: Vec2 = [6, 2]
const START = 0
const RANGE: [number, number] = [-1, 1]

const clampCell = ([x, y]: readonly [number, number]): Vec2 => [
  Math.min(WIDTH - 1, Math.max(0, Math.round(x))),
  Math.min(HEIGHT - 1, Math.max(0, Math.round(y))),
]
const same = (a: Vec2, b: Vec2) => a[0] === b[0] && a[1] === b[1]
const wallKey = (walls: Vec2[]) => walls.map(([x, y]) => `${x},${y}`).join(';')

/** The display names of the grid's actions, in the planners' order. */
const ACTION_NAMES = ['up', 'right', 'down', 'left']

/** The layout as text rows, top row first: walls, the +1 goal, the −1 trap and the start at the bottom-left. */
function layoutRows(walls: Vec2[], goal: Vec2, trap: Vec2): string[] {
  return Array.from({ length: HEIGHT }, (_, i) => {
    const y = HEIGHT - 1 - i
    return Array.from({ length: WIDTH }, (_, x) => {
      const c: Vec2 = [x, y]
      if (same(c, goal)) return 'G'
      if (same(c, trap)) return 'T'
      if (walls.some((w) => same(w, c))) return '#'
      return x === 0 && y === 0 ? 'S' : '.'
    }).join('')
  })
}

/** A click on the chart, in data coordinates (cells). */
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

/** A y range that only grows (aifn's `hold: 'union'`). */
function useHeldRange(fit: Range): Range {
  const [held, setHeld] = useState<Range>(fit)
  const next = unionRange([held, fit]) ?? fit
  if (next[0] !== held[0] || next[1] !== held[1]) setHeld(next)
  return next
}

type Algorithm = 'value-iteration' | 'policy-iteration'

/** One iterate: the value table, its greedy policy (−1 where no action is taken) and the largest change from the last. */
type Iterate = { V: Float64Array; policy: Int32Array; residual: number }

/**
 * Dynamic programming on an editable gridworld (an omai grid world, `./grid-model`, its tabular model solved by
 * omai's `valueIterationAlgorithm` or `policyIterationAlgorithm`), drawn by `./grid-chart`. Colour is the value table after k sweeps
 * (value iteration) or k improvement steps (policy iteration); arrows are the greedy policy. Walls toggle on click; the
 * +1 goal and the −1 trap are draggable.
 */
export function GridworldPlanner({ algorithm = 'value-iteration' }: { algorithm?: Algorithm }) {
  const vi = algorithm === 'value-iteration'
  const [walls, setWalls] = useState<Vec2[]>(START_WALLS)
  const [goal, setGoal] = useState<Vec2>(START_GOAL)
  const [trap, setTrap] = useState<Vec2>(START_TRAP)
  const tokens = useTokens()
  const { values: state, set } = useParams({ gamma: 0.9, noise: 0.2, step: -0.02 })

  const walled = wallKey(walls)
  const [gx, gy] = goal
  const [tx, ty] = trap
  const { gamma, noise, step: stepReward } = state
  // Arrival at a terminal pays the step reward; the planners add the terminal's value, discounted.
  const task = useMemo(() => {
    const ws = walled ? walled.split(';').map((w) => w.split(',').map(Number) as Vec2) : []
    const goalCell = gy * WIDTH + gx
    const trapCell = ty * WIDTH + tx
    return gridTask(layoutRows(ws, [gx, gy], [tx, ty]), {
      slip: noise,
      gamma,
      stepReward,
      goalReward: stepReward,
      trapReward: stepReward,
      hazard: 'end',
      terminalValue: (c) => (c === goalCell ? 1 : c === trapCell ? -1 : 0),
    })
  }, [walled, gx, gy, tx, ty, gamma, noise, stepReward])

  // The iterates from V₀ = 0 (value iteration) or from "always up" (policy iteration), with the sup-norm change from
  // the previous iterate. Policy iteration ends at the last policy that changed.
  const sweeps = useMemo((): Iterate[] => {
    const m = task.model
    const mdp = omaiMdp(m)
    const steps = vi
      ? Array.from(iterate(valueIterationAlgorithm(mdp, { tol: 1e-10 }), { maxSteps: MAX_SWEEPS }), ({ state }) => ({
          V: withTerminalValues(m, state.V),
          policy: greedyActions(m, qFromV(mdp, Array.from(state.V)), true),
        }))
      : Array.from(iterate(policyIterationAlgorithm(mdp), { maxSteps: MAX_IMPROVEMENTS + 1 }), ({ state }) => state)
          .filter((s, i) => i === 0 || s.changed > 0)
          .map((s) => ({
            V: withTerminalValues(m, s.V),
            policy: Int32Array.from(s.policy, (a, st) => (m.terminal[st] === 1 ? -1 : a)),
          }))
    return steps.map(({ V, policy }, i) => {
      const prev = i > 0 ? steps[i - 1].V : null
      const residual = prev ? Math.max(...V.map((v, j) => Math.abs(v - prev[j]))) : NaN
      return { V, policy, residual }
    })
  }, [task, vi])

  const last = sweeps.length - 1
  // One walk through the iterates, opening at k = 0; a new layout or setting starts it again.
  const walk = usePlayback(sweeps.length, { fps: 60 })
  const { pause, seek } = walk
  useEffect(() => {
    pause()
    seek(0)
  }, [sweeps, pause, seek])
  const k = Math.min(walk.frame, last)
  const { V, policy, residual } = sweeps[k]

  const toggleWall = (p: [number, number]) => {
    const c: Vec2 = clampCell(p)
    if (same(c, goal) || same(c, trap)) return
    setWalls((prev) => (prev.some((w) => same(w, c)) ? prev.filter((w) => !same(w, c)) : [...prev, c]))
  }
  // Dropping a terminal on a wall removes the wall; dropping it on the other terminal is refused.
  const place = (set: (c: Vec2) => void, other: Vec2) => (p: readonly [number, number]) => {
    const c = clampCell(p)
    if (same(c, other)) return
    setWalls((prev) => prev.filter((w) => !same(w, c)))
    set(c)
  }
  const reset = () => {
    setWalls(START_WALLS)
    setGoal(START_GOAL)
    setTrap(START_TRAP)
  }

  // Value iteration only: the sup-norm change per sweep against the contraction bound γᵏ · (first change).
  const residualSeries = useMemo(() => {
    const ks = sweeps.map((_, i) => i).slice(1)
    const first = sweeps[1]?.residual ?? 1
    return {
      ks,
      change: ks.map((i) => Math.max(sweeps[i].residual, 1e-12)),
      bound: ks.map((i) => Math.max(first * gamma ** (i - 1), 1e-12)),
    }
  }, [sweeps, gamma])
  const logRange = useHeldRange(
    ((): Range => {
      const e = extentOf([...residualSeries.change, ...residualSeries.bound].map(Math.log10)) ?? [-1, 0]
      return [10 ** Math.floor(e[0]), 10 ** Math.ceil(e[1])]
    })(),
  )

  const startAction = policy[START]

  const buildGrid = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          ...gridLayers(tokens, {
            width: task.width,
            height: task.height,
            kinds: task.kinds,
            values: V,
            range: RANGE,
            label: 'V',
            policy,
          }),
          ...(walls.length > 0
            ? [
                points([
                  { name: 'wall', x: walls.map((w) => w[0]), y: walls.map((w) => w[1]), colour: tokens.fg, size: 8 },
                ]),
              ]
            : []),
        ],
        { figure: fig, ...gridAxes(task.width, task.height) },
      ),
    [task, V, policy, walls, tokens],
  )
  const buildResidual = useCallback(
    (fig: Figure) =>
      cartesian(
        residualSeries.ks.length > 0
          ? [
              lines([
                { name: '‖V_k − V_(k−1)‖∞', x: residualSeries.ks, y: residualSeries.change, colour: tokens.tab0 },
                {
                  name: 'γ^(k−1) × first change',
                  x: residualSeries.ks,
                  y: residualSeries.bound,
                  colour: tokens.tab1,
                  dash: 'dashed',
                },
              ]),
            ]
          : [],
        {
          figure: fig,
          x: { label: 'sweep k', limits: [1, Math.max(2, last)] },
          y: { label: 'largest change', scale: 'log', limits: logRange },
        },
      ),
    [residualSeries, last, logRange, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title={vi ? 'Value iteration on a gridworld' : 'Policy iteration on a gridworld'}
      caption={
        vi
          ? 'Colour is the value table V_k after k sweeps of the Bellman optimality update, starting from V₀ = 0; arrows are the greedy policy with respect to V_k. Terminal cells pay +1 (goal) or −1 (trap) and end the episode; every other move pays the step reward. With noise, a move goes sideways with that probability, split between the two perpendicular directions. Click a cell to add or remove a wall (walls are the dark dots); drag the goal or the trap. Values spread outwards from the terminals one cell per sweep (cells without an arrow have no preferred action yet), and the greedy policy settles long before the values stop changing. Right: the largest change per sweep falls at least as fast as γᵏ. Step through the sweeps with the player, or drag the vertical line to choose k.'
          : 'Colour is the exact value V^π_k of the k-th policy, found by solving the linear Bellman expectation equations; arrows are π_k. The first policy moves up everywhere. Each step makes the policy greedy with respect to the current values, then re-evaluates it. Terminal cells pay +1 or −1 and end the episode; every other move pays the step reward, and with noise a move goes sideways. Click a cell to add or remove a wall (walls are the dark dots); drag the goal or the trap. Policy iteration stops after a handful of steps, when no action changes. Step through the improvements with the player.'
      }
      controls={
        <>
          <NumberField
            label="discount γ"
            value={gamma}
            onChange={(v) => set({ gamma: v })}
            min={0.5}
            max={0.99}
            step={0.01}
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
            label="step reward"
            value={stepReward}
            onChange={(v) => set({ step: v })}
            min={-0.2}
            max={0}
            step={0.01}
          />
          <Button variant="outline" size="sm" onClick={reset}>
            Reset layout
          </Button>
          <div className="w-full">
            <Player controller={walk} stamp={(i) => (vi ? `sweep ${i}` : `step ${i}`)} />
          </div>
        </>
      }
      readouts={[
        { label: vi ? 'sweeps to converge' : 'steps to converge', value: String(last) },
        { label: 'shown', value: `k = ${k}` },
        { label: 'largest change at k', value: k === 0 ? '–' : formatNumber(residual) },
        { label: 'V at bottom-left', value: formatNumber(V[START]) },
        { label: 'action there', value: startAction >= 0 ? ACTION_NAMES[startAction] : '–' },
      ]}
    >
      <div className={vi ? 'grid gap-4 md:grid-cols-[3fr_2fr]' : ''}>
        <div
          className={vi ? 'min-w-0' : 'mx-auto w-full max-w-[560px]'}
          role="img"
          aria-label="Gridworld value table with greedy policy arrows"
        >
          <ResponsiveChart
            aspect={(WIDTH + 1.6) / HEIGHT}
            build={buildGrid}
            overlay={
              <>
                <ClickCell onClick={toggleWall} />
                <DraggablePoints
                  points={[goal, trap]}
                  labels={['goal +1', 'trap −1']}
                  colour={(i) => (i === 0 ? tokens.tab2 : tokens.tab7)}
                  constrain={chain(onGrid(1), inBox([0, WIDTH - 1], [0, HEIGHT - 1]))}
                  onChange={(pts) => {
                    const g = pts[0]
                    const t = pts[1]
                    if (g && !same(clampCell(g), goal)) place(setGoal, trap)(g)
                    else if (t && !same(clampCell(t), trap)) place(setTrap, goal)(t)
                  }}
                />
              </>
            }
          />
        </div>
        {vi && (
          <ResponsiveChart
            className="min-w-0"
            aspect={288 / 340}
            narrowAspect={1.4}
            narrowBelow={200}
            build={buildResidual}
            overlay={
              <DraggableLine
                axis="x"
                value={Math.max(1, k)}
                onChange={(x) => seek(Math.round(x))}
                min={1}
                max={Math.max(2, last)}
                step={1}
                label="k"
              />
            }
          />
        )}
      </div>
    </FigureFrame>
  )
}
