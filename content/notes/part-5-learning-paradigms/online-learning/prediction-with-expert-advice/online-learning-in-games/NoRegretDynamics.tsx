import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { rockPaperScissors } from 'omai-engine/games'
import { type Dynamics, fromTriangle, toTriangle, traceDynamics } from '../_shared/games'

const GAME = rockPaperScissors()
const SQRT3 = Math.sqrt(3)
const CORNERS: [number, number][] = [
  [0, 0],
  [1, 0],
  [0.5, SQRT3 / 2],
  [0, 0],
]
const CENTRE = toTriangle([1 / 3, 1 / 3, 1 / 3])
const FLOOR = 1e-8

const DYNAMICS: { value: Dynamics; label: string }[] = [
  { value: 'hedge', label: 'Hedge' },
  { value: 'optimistic', label: 'optimistic Hedge' },
  { value: 'regret-matching', label: 'regret matching' },
]

/** Keeps a dragged start inside the simplex, at least 0.02 from every edge. */
const onSimplex = (p: readonly number[]): [number, number] => toTriangle(fromTriangle(p[0] ?? 0, p[1] ?? 0))

/**
 * Two learners in self-play on rock-paper-scissors: their strategies on the probability simplex, the running averages,
 * and the NashConv (duality gap) of both over the rounds.
 */
export function NoRegretDynamics() {
  const tokens = useTokens()
  const start1 = toTriangle([0.5, 0.25, 0.25])
  const start2 = toTriangle([0.25, 0.25, 0.5])
  const { values, set } = useParams({
    dynamics: 'hedge' as Dynamics,
    eta: 0.1,
    rounds: 1000,
    x1: start1[0],
    y1: start1[1],
    x2: start2[0],
    y2: start2[1],
  })
  const { dynamics, eta, rounds, x1, y1, x2, y2 } = values

  const trace = useMemo(
    () => traceDynamics(dynamics, GAME, { eta, rounds, start: [fromTriangle(x1, y1), fromTriangle(x2, y2)] }),
    [dynamics, eta, rounds, x1, y1, x2, y2],
  )

  const paths = useMemo(() => {
    const path = (rows: number[][][], player: number) => {
      const pts = rows.map((r) => toTriangle(r[player] ?? []))
      return { x: pts.map((p) => p[0]), y: pts.map((p) => p[1]) }
    }
    return {
      current: [path(trace.current, 0), path(trace.current, 1)],
      average: [path(trace.average, 0), path(trace.average, 1)],
    }
  }, [trace])

  const buildSimplex = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'simplex',
              x: CORNERS.map((c) => c[0]),
              y: CORNERS.map((c) => c[1]),
              colour: tokens.muted,
              width: 1,
            },
            ...paths.current.map((p, i) => ({
              name: `player ${i + 1}, strategy`,
              x: p.x,
              y: p.y,
              colour: i === 0 ? tokens.tab0 : tokens.tab1,
              width: 1,
              opacity: 0.6,
            })),
            ...paths.average.map((p, i) => ({
              name: `player ${i + 1}, average`,
              x: p.x,
              y: p.y,
              colour: i === 0 ? tokens.tab0 : tokens.tab1,
              width: 2.5,
            })),
          ]),
          points([
            { name: 'equilibrium', x: [CENTRE[0]], y: [CENTRE[1]], colour: tokens.fg, symbol: 'diamond', size: 9 },
            {
              name: 'actions',
              x: [0, 1, 0.5],
              y: [0, 0, SQRT3 / 2],
              colour: tokens.fg,
              symbol: 'none',
              labels: ['rock', 'paper', 'scissors'],
              labelOffset: [0, 14] as [number, number],
            },
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { show: false, splitLine: false, limits: [-0.12, 1.12] },
          y: { show: false, splitLine: false, limits: [-0.12, 0.96] },
        },
      ),
    [paths, tokens],
  )

  const gaps = useMemo(() => {
    const xs = Array.from({ length: rounds }, (_, t) => t + 1)
    return {
      xs,
      current: trace.gapCurrent.slice(1).map((g) => Math.max(g, FLOOR)),
      average: trace.gapAverage.slice(1).map((g) => Math.max(g, FLOOR)),
    }
  }, [trace, rounds])

  const buildGap = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'current strategies', x: gaps.xs, y: gaps.current, colour: tokens.tab2, width: 1.5 },
            { name: 'average strategies', x: gaps.xs, y: gaps.average, colour: tokens.tab3, width: 2.5 },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'round $t$', scale: 'log', limits: [1, rounds] },
          y: { label: 'NashConv (duality gap)', scale: 'log', limits: [FLOOR, 4] },
        },
      ),
    [gaps, rounds, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="No-regret learners playing rock-paper-scissors"
      caption="Two players repeat rock-paper-scissors (win 1, lose 1, draw 0), each running the chosen no-regret learner on the expected payoff of each action against the other's current strategy. Left: the probability simplex, with each player's strategy (thin) and its running average (thick); the diamond is the unique equilibrium, uniform play. Right: the NashConv, the sum of what the two players could gain by switching to a best response, for the current and the average strategies; it is zero only at equilibrium. Drag the two starting points. Hedge's strategies spiral outwards towards the edges while their averages close in on the centre. Optimistic Hedge counts the last round's payoffs twice, and its strategies themselves converge. Regret matching has no step size; its strategies run along the edges of the simplex, more than half the time on a single action, while the averages converge."
      controls={
        <>
          <Choice label="learner" value={dynamics} options={DYNAMICS} onChange={(v) => set({ dynamics: v })} />
          <NumberField
            label="step size $\eta$"
            value={eta}
            onChange={(v) => set({ eta: v })}
            min={0.005}
            max={2}
            log
            ladder={[0.03, 0.1, 0.3]}
          />
          <NumberField
            label="rounds $T$"
            value={rounds}
            onChange={(v) => set({ rounds: v })}
            min={10}
            max={5000}
            step={10}
            integer
            ladder={[100, 1000, 5000]}
          />
        </>
      }
      readouts={[
        { label: 'NashConv, current', value: formatNumber(trace.gapCurrent[rounds] ?? 0) },
        { label: 'NashConv, average', value: formatNumber(trace.gapAverage[rounds] ?? 0) },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-[2fr_3fr]">
        <ResponsiveChart
          className="min-w-0"
          square
          build={buildSimplex}
          overlay={
            <DraggablePoints
              points={[
                [x1, y1],
                [x2, y2],
              ]}
              constrain={onSimplex}
              onChange={(pts) => {
                const a = pts[0]
                const b = pts[1]
                if (a && b) set({ x1: a[0], y1: a[1], x2: b[0], y2: b[1] })
              }}
              colour={tokens.fg}
              labels={['player 1 start', 'player 2 start']}
            />
          }
        />
        <ResponsiveChart className="min-w-0" aspect={480 / 320} narrowAspect={350 / 280} build={buildGap} />
      </div>
    </FigureFrame>
  )
}
