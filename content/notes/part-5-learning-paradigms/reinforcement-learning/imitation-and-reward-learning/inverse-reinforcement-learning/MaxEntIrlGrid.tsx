import { useCallback, useEffect, useMemo, useState } from 'react'
import palette from '@design/palette.json'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  chain,
  DraggableLine,
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  onGrid,
  Player,
  ResponsiveChart,
  useColourMode,
  useParams,
  usePlayback,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { gridAxes, gridLayers, modeActions } from '../_shared/grid-draw'
import { GRID, irlStudy, MUD } from '../_shared/irl-study'

const W = GRID.width
const H = GRID.height

/**
 * Maximum-entropy IRL on a 5 x 5 grid (`../_shared/irl-study`): a soft-optimal expert's demonstrations under a reward
 * linear in two features, and the reward IRL recovers from them, iterate by iterate. The goal is draggable.
 */
export function MaxEntIrlGrid() {
  const t = useTokens()
  const mode = useColourMode()
  const ramp = useMemo(
    () => [...palette.diverging.negative, palette.diverging.midpoint[mode], ...palette.diverging.positive],
    [mode],
  )
  const { values, set } = useParams({ goalWeight: 2, mudWeight: -2, demos: 10, rate: 0.5, iterations: 60, seed: 1 })
  const { goalWeight, mudWeight, demos, rate, iterations, seed } = values
  const [goal, setGoal] = useState<[number, number]>([4, 4])
  const goalCell = goal[1] * W + goal[0]

  const study = useMemo(
    () => irlStudy({ goal: goalCell, theta: [goalWeight, mudWeight], demos, rate, iterations, seed }),
    [goalCell, goalWeight, mudWeight, demos, rate, iterations, seed],
  )
  const n = study.iterates.length
  const walk = usePlayback(n, { fps: 60 })
  const { pause, seek } = walk
  useEffect(() => {
    pause()
    seek(0)
  }, [study, pause, seek])
  const k = Math.min(walk.frame, n - 1)
  const now = study.iterates[k]
  const top = Math.max(Math.abs(goalWeight), Math.abs(mudWeight), ...now.reward.map(Math.abs), 0.5)
  const range = useMemo((): [number, number] => [-top, top], [top])
  const marks = useMemo(
    () => [
      { cell: GRID.start, text: 'S' },
      { cell: goalCell, text: 'G' },
    ],
    [goalCell],
  )

  const buildTrue = useCallback(
    (fig: Figure) =>
      cartesian(
        gridLayers(t, {
          width: W,
          height: H,
          values: study.reward,
          range,
          ramp,
          label: 'true $r$',
          outlined: MUD,
          marks,
          paths: study.demos,
        }),
        { figure: fig, ...gridAxes(W, H) },
      ),
    [study, t, ramp, range, marks],
  )
  const buildLearnt = useCallback(
    (fig: Figure) =>
      cartesian(
        gridLayers(t, {
          width: W,
          height: H,
          values: now.reward,
          range,
          ramp,
          label: 'learnt $r$',
          outlined: MUD,
          marks,
          arrows: modeActions(now.policy),
        }),
        { figure: fig, ...gridAxes(W, H) },
      ),
    [now, t, ramp, range, marks],
  )
  const buildWeights = useCallback(
    (fig: Figure) => {
      const xs = study.iterates.map((_, i) => i)
      return cartesian(
        [
          lines([
            { name: 'goal weight', x: xs, y: study.iterates.map((it) => it.theta[0]), colour: t.tab0 },
            { name: 'mud weight', x: xs, y: study.iterates.map((it) => it.theta[1]), colour: t.tab3 },
            { name: 'true goal weight', x: [0, n - 1], y: [goalWeight, goalWeight], colour: t.tab0, dash: 'dashed' },
            { name: 'true mud weight', x: [0, n - 1], y: [mudWeight, mudWeight], colour: t.tab3, dash: 'dashed' },
          ]),
        ],
        { figure: fig, x: { label: 'iteration', limits: [0, Math.max(1, n - 1)] }, y: { label: 'weight $\\theta$' } },
      )
    },
    [study, n, goalWeight, mudWeight, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Maximum-entropy inverse reinforcement learning on a gridworld"
      caption="Left: the true reward $r(s) = \theta_{\mathrm{goal}} \cdot [s$ is the goal$] + \theta_{\mathrm{mud}} \cdot [s$ is mud$]$ (mud cells outlined) and the expert's demonstrations from S, 40 steps each. The expert is soft-optimal: it picks each move with probability proportional to $\exp Q(s, a)$, so it wanders but prefers high-value moves. A move slips sideways with probability 0.1. Middle: the reward recovered by maximum-entropy IRL after $k$ gradient steps, with the most likely move of its maximum-entropy policy. Right: the two recovered weights against the true ones (dashed). Each step moves $\theta$ by the learning rate times the gap between the demonstrations' discounted feature counts and the counts the current policy expects. Drag the goal (the green handle); step through the iterations with the player or drag the vertical line."
      controls={
        <>
          <NumberField
            label="true goal weight"
            value={goalWeight}
            onChange={(v) => set({ goalWeight: v })}
            min={0}
            max={5}
            step={0.5}
          />
          <NumberField
            label="true mud weight"
            value={mudWeight}
            onChange={(v) => set({ mudWeight: v })}
            min={-5}
            max={2}
            step={0.5}
          />
          <NumberField
            label="demonstrations"
            value={demos}
            onChange={(v) => set({ demos: v })}
            min={1}
            max={200}
            step={1}
            integer
            ladder={[1, 3, 10, 50, 200]}
          />
          <NumberField
            label="learning rate"
            value={rate}
            onChange={(v) => set({ rate: v })}
            min={0.05}
            max={2}
            step={0.05}
            ladder={[0.1, 0.5, 1]}
          />
          <NumberField
            label="iterations"
            value={iterations}
            onChange={(v) => set({ iterations: v })}
            min={5}
            max={300}
            step={5}
            integer
            ladder={[20, 60, 200]}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={99} step={1} integer />
          <div className="w-full">
            <Player controller={walk} stamp={(i) => `iteration ${i}`} />
          </div>
        </>
      }
      readouts={[
        { label: 'iteration', value: String(k) },
        { label: 'learnt goal weight', value: formatNumber(now.theta[0]) },
        { label: 'learnt mud weight', value: formatNumber(now.theta[1]) },
        { label: 'feature-count gap', value: formatNumber(now.gap) },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-3">
        <div className="min-w-0" role="img" aria-label="True reward and demonstrations">
          <ResponsiveChart
            square
            build={buildTrue}
            overlay={
              <DraggablePoints
                points={[goal]}
                labels={['goal']}
                colour={() => t.tab2}
                constrain={chain(onGrid(1), inBox([0, W - 1], [0, H - 1]))}
                onChange={(pts) => {
                  const p = pts[0]
                  if (p && !(p[0] === 0 && p[1] === 0)) setGoal([p[0], p[1]])
                }}
              />
            }
          />
        </div>
        <ResponsiveChart className="min-w-0" square build={buildLearnt} />
        <ResponsiveChart
          className="min-w-0"
          square
          build={buildWeights}
          overlay={
            <DraggableLine
              colour={t.tab1}
              axis="x"
              value={k}
              onChange={(x) => seek(Math.max(0, Math.min(n - 1, Math.round(x))))}
              min={0}
              max={Math.max(1, n - 1)}
              step={1}
              label="$k$"
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
