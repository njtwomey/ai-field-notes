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
  useParams,
  usePlayback,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { gailStudy } from '../_shared/gail-study'
import { gridAxes, gridFigure, gridLayers, modeActions } from '../_shared/grid-draw'
import { GRID, MUD } from '../_shared/irl-study'

const W = GRID.width
const H = GRID.height
const THETA: [number, number] = [2, -2]

/**
 * Adversarial imitation on the 5 x 5 grid with exact occupancy measures (`../_shared/gail-study`): the expert's state
 * occupancy, the policy's at round k, the discriminator's reward, and the divergence and true return by round.
 */
export function OccupancyMatching() {
  const t = useTokens()
  const { values, set } = useParams({ step: 0.25, rounds: 30 })
  const { step, rounds } = values
  const [goal, setGoal] = useState<[number, number]>([4, 4])
  const goalCell = goal[1] * W + goal[0]
  const study = useMemo(() => gailStudy({ goal: goalCell, theta: THETA, rounds, step }), [goalCell, rounds, step])
  const n = study.rounds.length
  const walk = usePlayback(n, { fps: 60 })
  const { pause, seek } = walk
  useEffect(() => {
    pause()
    seek(0)
  }, [study, pause, seek])
  const k = Math.min(walk.frame, n - 1)
  const now = study.rounds[k]
  const top = Math.max(...study.expertOccupancy, ...now.occupancy)
  const marks = useMemo(
    () => [
      { cell: GRID.start, text: 'S' },
      { cell: goalCell, text: 'G' },
    ],
    [goalCell],
  )

  const buildExpert = useCallback(
    (fig: Figure) =>
      cartesian(
        gridLayers(t, {
          width: W,
          height: H,
          values: study.expertOccupancy,
          range: [0, top],
          ramp: palette.sequential,
          label: '$\\rho_E$',
          outlined: MUD,
          marks,
        }),
        { figure: gridFigure(fig), ...gridAxes(W, H), adjustable: 'box' },
      ),
    [study, top, marks, t],
  )
  const buildPolicy = useCallback(
    (fig: Figure) =>
      cartesian(
        gridLayers(t, {
          width: W,
          height: H,
          values: now.occupancy,
          range: [0, top],
          ramp: palette.sequential,
          label: '$\\rho_\\pi$',
          outlined: MUD,
          marks,
          arrows: modeActions(now.policy),
        }),
        { figure: gridFigure(fig), ...gridAxes(W, H), adjustable: 'box' },
      ),
    [now, top, marks, t],
  )
  const buildReward = useCallback(
    (fig: Figure) =>
      cartesian(
        gridLayers(t, {
          width: W,
          height: H,
          values: now.reward,
          range: [0, 3],
          ramp: palette.sequential,
          label: 'reward',
          outlined: MUD,
          marks,
        }),
        { figure: gridFigure(fig), ...gridAxes(W, H), adjustable: 'box' },
      ),
    [now, marks, t],
  )
  const buildCurves = useCallback(
    (fig: Figure) => {
      const xs = study.rounds.map((_, i) => i)
      return cartesian(
        [
          lines([
            { name: 'JS divergence (nats)', x: xs, y: study.rounds.map((r) => r.divergence), colour: t.tab1 },
            {
              name: 'policy return ÷ expert return',
              x: xs,
              y: study.rounds.map((r) => r.value / study.expertValue),
              colour: t.tab2,
            },
          ]),
        ],
        { figure: fig, x: { label: 'round', limits: [0, Math.max(1, n - 1)] }, y: { limits: [-1.2, 1.4] } },
      )
    },
    [study, n, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Adversarial imitation matches occupancy measures"
      caption="The expert acts soft-optimally on the 5 × 5 grid (goal reward 2, mud −2, moves slip with probability 0.1) and the learner never sees that reward. Left: the expert's discounted state occupancy $\rho_E$. Middle: the learner's occupancy $\rho_\pi$ after $k$ rounds and its most likely moves; it starts uniform. Each round sets the discriminator to its optimum $D = \rho_E / (\rho_E + \rho_\pi)$ for the current occupancies, rewards the learner with $-\log(1 - D)$ (right, averaged over the learner's actions) and takes one policy step of size $\eta$ towards that reward. Bottom: the Jensen–Shannon divergence between the two state-action occupancies and the learner's true return as a share of the expert's. At convergence the reward is $\log 2 \approx 0.69$ in every cell: it carries no information about the task. From a step size of about 0.8 upwards the rounds oscillate instead of settling. Drag the goal (the pink handle); step through the rounds with the player or drag the vertical line."
      controls={
        <>
          <NumberField
            label="policy step $\eta$"
            value={step}
            onChange={(v) => set({ step: v })}
            min={0.05}
            max={3}
            step={0.05}
            ladder={[0.1, 0.25, 0.5, 1, 2]}
          />
          <NumberField
            label="rounds"
            value={rounds}
            onChange={(v) => set({ rounds: v })}
            min={5}
            max={200}
            step={5}
            integer
            ladder={[10, 30, 100]}
          />
          <div className="w-full">
            <Player controller={walk} stamp={(i) => `round ${i}`} />
          </div>
        </>
      }
      readouts={[
        { label: 'round', value: String(k) },
        { label: 'JS divergence', value: formatNumber(now.divergence) },
        {
          label: 'true return, learner / expert',
          value: `${formatNumber(now.value)} / ${formatNumber(study.expertValue)}`,
        },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-3">
        <div className="min-w-0" role="img" aria-label="Expert state occupancy">
          <ResponsiveChart
            square
            build={buildExpert}
            overlay={
              <DraggablePoints
                points={[goal]}
                labels={['goal']}
                colour={() => t.tab4}
                constrain={chain(onGrid(1), inBox([0, W - 1], [0, H - 1]))}
                onChange={(pts) => {
                  const p = pts[0]
                  if (p && !(p[0] === 0 && p[1] === 0)) setGoal([p[0], p[1]])
                }}
              />
            }
          />
        </div>
        <ResponsiveChart className="min-w-0" square build={buildPolicy} />
        <ResponsiveChart className="min-w-0" square build={buildReward} />
      </div>
      <ResponsiveChart
        aspect={720 / 220}
        build={buildCurves}
        overlay={
          <DraggableLine
            colour={t.tab0}
            axis="x"
            value={k}
            onChange={(x) => seek(Math.max(0, Math.min(n - 1, Math.round(x))))}
            min={0}
            max={Math.max(1, n - 1)}
            step={1}
            label="round"
          />
        }
      />
    </FigureFrame>
  )
}
