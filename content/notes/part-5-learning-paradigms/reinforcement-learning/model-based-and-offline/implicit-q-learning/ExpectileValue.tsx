import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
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
import { expectile } from 'omai-engine/stats'

/** How often each of the four actions appears at this state in the dataset. */
const COUNTS = [6, 3, 8, 3]
const ACTIONS = [1, 2, 3, 4]
const UNSEEN_X = 5.2
const Q_RANGE: [number, number] = [-3, 3]
const TAU_AXIS = Array.from({ length: 101 }, (_, i) => 0.5 + 0.0049 * i)

/**
 * The expectile value of implicit Q-learning at one state: V_τ of the Q-values of the actions in the data, weighted by
 * their counts, between their mean (τ = 0.5) and their maximum (τ → 1). An action outside the data never enters.
 */
export function ExpectileValue() {
  const t = useTokens()
  const { values, set } = useParams({ tau: 0.9, q1: -1.2, q2: 0.8, q3: -0.4, q4: 1.5, unseen: 2.6 })
  const { tau, unseen } = values
  const qs = useMemo(() => [values.q1, values.q2, values.q3, values.q4], [values.q1, values.q2, values.q3, values.q4])
  const v = expectile(qs, tau, { weights: COUNTS })
  const mean = expectile(qs, 0.5, { weights: COUNTS })
  const max = Math.max(...qs)
  const curve = useMemo(() => TAU_AXIS.map((x) => expectile(qs, x, { weights: COUNTS })), [qs])

  const buildActions = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'mean ($\\tau = 0.5$)',
              x: [0.5, 4.5],
              y: [mean, mean],
              colour: t.muted,
              dash: 'dashed',
              width: 1.5,
            },
            { name: 'largest in-data $Q$', x: [0.5, 4.5], y: [max, max], colour: t.muted, dash: 'dotted', width: 1.5 },
            { name: `$V$ at $\\tau$ = ${tau}`, x: [0.5, 4.5], y: [v, v], colour: t.tab1, width: 2.5 },
          ]),
          points([
            {
              name: 'in-data actions (size: count)',
              x: ACTIONS,
              y: qs,
              colour: t.tab0,
              sizes: COUNTS.map((n) => 4 + 1.6 * n),
              labels: COUNTS.map((n) => `$n$ = ${n}`),
              labelOffset: [14, 0],
            },
            {
              name: 'action not in the data',
              x: [UNSEEN_X],
              y: [unseen],
              colour: t.muted,
              size: 9,
              labels: ['never tried'],
              labelOffset: [0, -14],
            },
          ]),
        ],
        {
          figure: fig,
          title: '$Q(s, a)$ at one state, and the value $V(s)$ that IQL fits',
          x: { label: 'action', limits: [0.3, 6] },
          y: { label: '$Q(s, a)$', limits: Q_RANGE },
        },
      ),
    [qs, v, mean, max, tau, unseen, t],
  )

  const buildCurve = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: '$V_\\tau$', x: TAU_AXIS, y: curve, colour: t.tab1, width: 2 },
            { name: 'largest in-data $Q$', x: [0.5, 1], y: [max, max], colour: t.muted, dash: 'dotted', width: 1.5 },
          ]),
          points([{ x: [tau], y: [v], colour: t.fg, symbol: 'diamond', size: 10 }]),
        ],
        {
          figure: fig,
          title: 'the expectile against $\\tau$',
          x: { label: 'expectile $\\tau$', limits: [0.5, 1] },
          y: { label: '$V_\\tau(s)$', limits: Q_RANGE },
        },
      ),
    [curve, max, tau, v, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The expectile value of implicit Q-learning"
      caption="One state with four actions in the dataset, tried 6, 3, 8 and 3 times, and a fifth action that the data never tried. Implicit Q-learning fits $V(s)$ by expectile regression on $Q(s, a)$ over the dataset's pairs, so each in-data action enters with its count. The $\tau$-expectile minimises the squared error weighted by $\tau$ above the fit and $1 - \tau$ below it. At $\tau = 0.5$ it is the count-weighted mean, the value of the behaviour policy. As $\tau$ grows towards 1 it rises towards the largest in-data Q-value, the value of the best action the data contains. The untried action's Q-value, however large, never enters. Drag the in-data Q-values and the untried one up and down."
      controls={
        <NumberField
          label="expectile $\tau$"
          value={tau}
          onChange={(x) => set({ tau: x })}
          min={0.5}
          max={0.99}
          step={0.01}
          ladder={[0.5, 0.7, 0.9, 0.99]}
        />
      }
      readouts={[
        { label: 'mean ($\\tau = 0.5$)', value: formatNumber(mean) },
        { label: `$V$ at $\\tau = ${tau}$`, value: formatNumber(v) },
        { label: 'largest in-data $Q$', value: formatNumber(max) },
        { label: 'untried action $Q$', value: formatNumber(unseen) },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-[3fr_2fr]">
        <ResponsiveChart
          aspect={1.4}
          build={buildActions}
          overlay={
            <DraggablePoints
              colour={t.tab2}
              points={[...qs.map((q, i): [number, number] => [ACTIONS[i] ?? 0, q]), [UNSEEN_X, unseen]]}
              labels={['Q of action 1', 'Q of action 2', 'Q of action 3', 'Q of action 4', 'Q of the untried action']}
              constrainEach={(i) => inBox(i < 4 ? [ACTIONS[i] ?? 0, ACTIONS[i] ?? 0] : [UNSEEN_X, UNSEEN_X], Q_RANGE)}
              onChange={(pts) => {
                const y = pts.map((p) => Math.round(p[1] * 20) / 20)
                set({ q1: y[0] ?? 0, q2: y[1] ?? 0, q3: y[2] ?? 0, q4: y[3] ?? 0, unseen: y[4] ?? 0 })
              }}
            />
          }
        />
        <ResponsiveChart aspect={1.1} build={buildCurve} />
      </div>
    </FigureFrame>
  )
}
