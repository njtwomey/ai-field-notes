import { useCallback, useMemo } from 'react'
import { cartesian, contours, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { linspace, toFlat } from 'omai-engine/tensor'
import { ascentPath, expectedReward, policyOf, type Vec2 } from '../_shared/softmax-bandit'

/** Rewards of the three arms; the third arm's logit is fixed at 0. */
const REWARDS = [1, 0, 0.5]
const LIM = 4
const AXIS = toFlat(linspace(-LIM, LIM, 41))
const KEEP = inBox([-3.5, 3.5], [-3.5, 3.5])

/**
 * Vanilla and natural policy-gradient ascent on a three-armed softmax bandit from the same start: their paths over the
 * expected-reward contours of the parameter plane, and the expected reward after each step.
 */
export function NaturalGradientPaths() {
  const t = useTokens()
  const { values, set } = useParams({ s1: -2.5, s2: 2.5, eta: 0.5, steps: 40 })
  const { s1, s2, eta, steps } = values
  const start: Vec2 = useMemo(() => [s1, s2], [s1, s2])

  const reward = useMemo(() => AXIS.map((y) => AXIS.map((x) => expectedReward([x, y], REWARDS))), [])
  const paths = useMemo(
    () => ({
      vanilla: ascentPath(start, REWARDS, 'vanilla', eta, steps),
      natural: ascentPath(start, REWARDS, 'natural', eta, steps),
    }),
    [start, eta, steps],
  )
  const iterations = useMemo(() => Array.from({ length: steps + 1 }, (_, k) => k), [steps])
  const xs = (path: Vec2[]) => path.map((p) => p[0])
  const ys = (path: Vec2[]) => path.map((p) => p[1])

  const buildPlane = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          contours(reward, { x: AXIS, y: AXIS, levels: [0.1, 0.3, 0.5, 0.7, 0.9], colour: t.muted, width: 1 }),
          lines([
            {
              name: 'vanilla gradient',
              x: xs(paths.vanilla.theta),
              y: ys(paths.vanilla.theta),
              colour: t.tab1,
              markers: true,
            },
            {
              name: 'natural gradient',
              x: xs(paths.natural.theta),
              y: ys(paths.natural.theta),
              colour: t.tab0,
              markers: true,
            },
          ]),
          points([{ name: 'start', x: [start[0]], y: [start[1]], colour: t.fg, size: 9 }]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          legend: false,
          x: { label: '$\\theta_1$ (logit of arm 1)', limits: [-LIM, LIM] },
          y: { label: '$\\theta_2$ (logit of arm 2)', limits: [-LIM, LIM] },
        },
      ),
    [reward, paths, start, t],
  )
  const buildReward = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'vanilla gradient', x: iterations, y: paths.vanilla.reward, colour: t.tab1 },
            { name: 'natural gradient', x: iterations, y: paths.natural.reward, colour: t.tab0 },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'step', limits: [0, steps] },
          y: { label: 'expected reward $J$', limits: [0, 1] },
        },
      ),
    [iterations, paths, steps, t],
  )

  const p0 = policyOf(start)
  const last = (r: number[]) => r[r.length - 1]
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Vanilla and natural gradient on a softmax bandit"
      caption="Three arms pay 1, 0 and 0.5, and the policy is a softmax of the logits $(\theta_1, \theta_2, 0)$. Left: contours of the expected reward over the logits, and the paths of plain gradient ascent (orange) and natural gradient ascent (blue) with the same step size. Drag the start. The natural gradient of this policy is the constant vector $(r_1 - r_3, r_2 - r_3) = (0.5, -0.5)$, so its path is a straight line travelled at constant speed. The plain gradient is the natural one multiplied by the Fisher matrix, which shrinks to zero as the policy nears a deterministic one: started near arm 2, the plain gradient crawls along the plateau. Right: the expected reward after each step."
      controls={
        <>
          <NumberField
            label="step size $\eta$"
            value={eta}
            onChange={(v) => set({ eta: v })}
            min={0.05}
            max={5}
            log
            ladder={[0.1, 0.25, 0.5, 1, 2]}
          />
          <NumberField
            label="steps"
            value={steps}
            onChange={(v) => set({ steps: v })}
            min={5}
            max={200}
            integer
            ladder={[10, 20, 40, 100, 200]}
          />
        </>
      }
      readouts={[
        { label: '$\\pi$ at the start', value: p0.map((v) => formatNumber(v)).join(', ') },
        { label: '$J$ after the last step, vanilla', value: formatNumber(last(paths.vanilla.reward)) },
        { label: '$J$ after the last step, natural', value: formatNumber(last(paths.natural.reward)) },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart
          square
          build={buildPlane}
          overlay={
            <DraggablePoints
              points={[start]}
              labels={['start']}
              colour={t.tab2}
              constrain={KEEP}
              onChange={(pts) => {
                const q = pts[0]
                if (q) set({ s1: Number(q[0].toFixed(2)), s2: Number(q[1].toFixed(2)) })
              }}
            />
          }
        />
        <ResponsiveChart aspect={1.1} build={buildReward} />
      </div>
    </FigureFrame>
  )
}
