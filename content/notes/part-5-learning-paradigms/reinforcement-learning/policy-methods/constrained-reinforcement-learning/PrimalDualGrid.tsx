import { useCallback, useEffect, useMemo } from 'react'
import palette from '@design/palette.json'
import { annotations, cartesian, heatmap, lines, points, vectorField } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  useParams,
  usePlayback,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import {
  colOf,
  COLS,
  constrainedOptimum,
  GOAL,
  HAZARDS,
  hazardGrid,
  MOVES,
  N_STATES,
  occupancy,
  primalDualTrace,
  rowOf,
  ROWS,
  START,
} from '../_shared/hazard-grid'

const GAMMA = 0.9
const SLIP = 0.1
/** The largest discounted visit count drawn: the colour scale is fixed so frames compare. */
const VISITS = 1.5
/** A vertical line at the iteration shown. */
const markerAt = (at: number, top: number, colour: string) =>
  lines([{ name: 'this iteration', x: [at, at], y: [0, top], colour }])
const fmt = (v: number) => (Number.isFinite(v) ? formatNumber(Number(v.toPrecision(3))) : '–')

/**
 * The natural policy gradient primal-dual method on a gridworld with a hazard wall: the policy and its discounted
 * visits at one iteration, and the cost, reward and multiplier over the iterations, against the constrained optimum
 * from the linear program.
 */
export function PrimalDualGrid() {
  const t = useTokens()
  const { values, set } = useParams({ limit: 0.4, policyRate: 0.05, dualRate: 0.5, iterations: 600 })
  const { limit, policyRate, dualRate, iterations } = values
  const grid = useMemo(() => hazardGrid(SLIP, GAMMA), [])
  const optimum = useMemo(() => constrainedOptimum(grid, limit), [grid, limit])
  const trace = useMemo(
    () => primalDualTrace(grid, { limit, steps: iterations, policyRate, dualRate }),
    [grid, limit, iterations, policyRate, dualRate],
  )
  const playback = usePlayback(trace.length, { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [trace, pause, seek])
  const at = Math.min(playback.frame, trace.length - 1)
  const frame = trace[at]
  const ks = useMemo(() => trace.map((f) => f.iteration), [trace])

  const visits = useMemo(() => occupancy(grid, frame.policy), [grid, frame])
  const image = useMemo(
    () =>
      Array.from({ length: ROWS }, (_, r) =>
        Array.from({ length: COLS }, (_, c) => Math.min(VISITS, visits[r * COLS + c])),
      ),
    [visits],
  )
  // The policy's expected move in each state, as an arrow from the cell's centre.
  const arrows = useMemo(
    () =>
      Array.from({ length: N_STATES }, (_, s) => s)
        .filter((s) => s !== GOAL)
        .map((s) => {
          const p = frame.policy[s]
          const dx = p.reduce((acc, q, a) => acc + q * MOVES[a][0], 0)
          const dy = p.reduce((acc, q, a) => acc + q * MOVES[a][1], 0)
          const x = colOf(s)
          const y = rowOf(s)
          return { from: [x, y] as const, to: [x + 0.42 * dx, y + 0.42 * dy] as const, magnitude: Math.hypot(dx, dy) }
        })
        .filter((a) => a.magnitude > 0.05),
    [frame],
  )

  const buildGrid = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          heatmap(image, {
            x: [0, COLS - 1],
            y: [0, ROWS - 1],
            smooth: 'cells',
            ramp: palette.sequential,
            range: [0, VISITS],
            label: 'visits',
          }),
          annotations({
            regions: HAZARDS.map((h) => ({
              x: [colOf(h) - 0.5, colOf(h) + 0.5] as [number, number],
              y: [rowOf(h) - 0.5, rowOf(h) + 0.5] as [number, number],
              colour: t.tab7,
            })),
          }),
          vectorField(arrows, { colour: t.fg, width: 2 }),
          points([
            {
              name: 'cells',
              x: [colOf(START), colOf(GOAL), ...HAZARDS.map(colOf)],
              y: [rowOf(START) - 0.32, rowOf(GOAL), ...HAZARDS.map((h) => rowOf(h) - 0.32)],
              labels: ['start', 'goal', ...HAZARDS.map(() => 'hazard')],
              labelPosition: 'inside',
              labelColour: t.fg,
              symbol: 'none',
            },
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          adjustable: 'box',
          x: { label: 'column', limits: [-0.5, COLS - 0.5] },
          y: { label: 'row', limits: [-0.5, ROWS - 0.5] },
        },
      ),
    [image, arrows, t],
  )

  const costTop = Math.max(1.1, limit * 1.2)
  const buildCost = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          markerAt(at, costTop, t.muted),
          lines([
            { name: 'cost $J_c$ of the iterate', x: ks, y: trace.map((f) => f.cost), colour: t.tab7, width: 1.5 },
            {
              name: 'cost of the averaged policy',
              x: ks,
              y: trace.map((f) => f.averageCost),
              colour: t.tab7,
              dash: 'dashed',
              width: 2,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'iteration', limits: [0, iterations] },
          y: { label: 'expected discounted cost', limits: [0, costTop] },
        },
      ),
    [ks, trace, at, costTop, iterations, t],
  )
  const buildReward = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          markerAt(at, 0.8, t.muted),
          lines([
            { name: 'reward $J_r$ of the iterate', x: ks, y: trace.map((f) => f.reward), colour: t.tab0, width: 1.5 },
            {
              name: 'reward of the averaged policy',
              x: ks,
              y: trace.map((f) => f.averageReward),
              colour: t.tab0,
              dash: 'dashed',
              width: 2,
            },
            ...(optimum.feasible
              ? [
                  {
                    name: 'constrained optimum',
                    x: [0, iterations],
                    y: [optimum.reward, optimum.reward],
                    colour: t.fg,
                    dash: 'dotted' as const,
                  },
                ]
              : []),
          ]),
        ],
        {
          figure: fig,
          x: { label: 'iteration', limits: [0, iterations] },
          y: { label: 'expected discounted reward', limits: [0, 0.8] },
        },
      ),
    [ks, trace, at, optimum, iterations, t],
  )
  const lambdaTop = Math.max(1, ...trace.map((f) => f.lambda)) * 1.05
  const buildLambda = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          markerAt(at, lambdaTop, t.muted),
          lines([
            { name: 'multiplier $\\lambda$', x: ks, y: trace.map((f) => f.lambda), colour: t.tab1, width: 1.5 },
            ...(optimum.feasible
              ? [
                  {
                    name: 'optimal multiplier $\\lambda^*$',
                    x: [0, iterations],
                    y: [optimum.lambda, optimum.lambda],
                    colour: t.fg,
                    dash: 'dotted' as const,
                  },
                ]
              : []),
          ]),
        ],
        {
          figure: fig,
          x: { label: 'iteration', limits: [0, iterations] },
          y: { label: '$\\lambda$', limits: [0, lambdaTop] },
        },
      ),
    [ks, trace, at, optimum, iterations, lambdaTop, t],
  )

  const start = frame.policy[START]
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Primal-dual policy optimisation on a gridworld with a hazard wall"
      caption="A 5 × 3 grid: the agent starts bottom left and earns 1 on reaching the goal bottom right (discount 0.9); each move slips sideways with probability 0.1; each step that lands on a red hazard cell costs 1. The short route crosses the hazard in 4 moves, the safe route climbs over the wall in 8. Each iteration evaluates the policy exactly, multiplies its action probabilities by the exponentiated Lagrangian advantage of $r - \lambda c$, and raises $\lambda$ when the cost exceeds the limit. Top left: the policy's expected move in each cell (arrows) and its discounted visits (shading, capped at 1.5) at the iteration shown; step through with the player. Drag the horizontal line on the cost chart to set the limit $d$. The dotted lines are the constrained optimum from the linear program. For limits between about 0.01 and 0.96 it randomises between two actions in one cell; at the default limit of 0.4 that cell is the start, where it goes up with probability 0.6 and right with probability 0.4. The iterates oscillate around the limit, and the averaged policy (dashed) converges towards it."
      playback={playback}
      controls={
        <>
          <NumberField
            label="cost limit $d$"
            value={limit}
            onChange={(v) => set({ limit: v })}
            min={0}
            max={1.2}
            step={0.01}
            ladder={[0.05, 0.2, 0.4, 0.6, 0.9]}
          />
          <NumberField
            label="policy step $\eta$"
            value={policyRate}
            onChange={(v) => set({ policyRate: v })}
            min={0.005}
            max={1}
            log
            ladder={[0.01, 0.05, 0.1, 0.5]}
          />
          <NumberField
            label="dual step $\eta_\lambda$"
            value={dualRate}
            onChange={(v) => set({ dualRate: v })}
            min={0.01}
            max={5}
            log
            ladder={[0.1, 0.5, 1, 2]}
          />
          <NumberField
            label="iterations"
            value={iterations}
            onChange={(v) => set({ iterations: v })}
            min={20}
            max={2000}
            integer
            ladder={[100, 300, 600, 1000, 2000]}
          />
          <div className="w-full">
            <Player controller={playback} stamp={(f) => `iteration ${Math.min(f, trace.length - 1)}`} />
          </div>
        </>
      }
      readouts={[
        { label: '$\\lambda$ at this iteration', value: fmt(frame.lambda) },
        { label: 'reward $J_r$, cost $J_c$', value: `${fmt(frame.reward)}, ${fmt(frame.cost)}` },
        { label: 'P(up), P(right) at the start', value: `${fmt(start[0])}, ${fmt(start[1])}` },
        {
          label: 'optimum: $J_r^*$, $\\lambda^*$, P(up) at the start',
          value: optimum.feasible
            ? `${fmt(optimum.reward)}, ${fmt(optimum.lambda)}, ${fmt(optimum.policy[START][0])}`
            : 'no policy meets the limit',
        },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={1.4} build={buildGrid} />
        <ResponsiveChart
          className="min-w-0"
          aspect={1.4}
          build={buildCost}
          overlay={
            <DraggableLine
              axis="y"
              value={limit}
              onChange={(v) => set({ limit: Number(v.toFixed(2)) })}
              min={0}
              max={1.2}
              step={0.01}
              label="limit $d$"
              colour={t.tab2}
            />
          }
        />
        <ResponsiveChart className="min-w-0" aspect={1.4} build={buildReward} />
        <ResponsiveChart className="min-w-0" aspect={1.4} build={buildLambda} />
      </div>
    </FigureFrame>
  )
}
