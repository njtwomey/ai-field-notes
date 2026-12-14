import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  alongAxis,
  chain,
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  onGrid,
  ResponsiveChart,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { rk4 } from '../../_shared/control'

const G_OVER_L = 9.81
const DAMPING = 0.5
const DT = 0.01
const T_END = 8

function simulate(theta0: number, linear: boolean) {
  const f = ([th, om]: number[]) => [om, -G_OVER_L * (linear ? th : Math.sin(th)) - DAMPING * om]
  const t: number[] = []
  const y: number[] = []
  let x = [theta0, 0]
  for (let k = 0; k <= T_END / DT; k++) {
    t.push(k * DT)
    y.push(x[0])
    x = rk4(f, x, DT)
  }
  return { t, y }
}

/** θ₀ as its slider kept it: on the vertical axis, whole degrees from 2 to 175. */
const KEEP_THETA0 = chain(alongAxis('y', 0), inBox([0, 0], [2, 175]), onGrid(1))

export function PendulumLinearisation() {
  const { values, set } = useParams({ theta0: 30 })
  const tokens = useTokens()

  const { nl, lin, maxError } = useMemo(() => {
    const rad = (values.theta0 * Math.PI) / 180
    const nonlinear = simulate(rad, false)
    const linear = simulate(rad, true)
    const err = Math.max(...nonlinear.y.map((v, i) => Math.abs(v - linear.y[i])))
    return { nl: nonlinear, lin: linear, maxError: (err * 180) / Math.PI }
  }, [values.theta0])

  const build = useCallback(
    (fig: Figure) => {
      const deg = (v: number[]) => v.map((r) => (r * 180) / Math.PI)
      return cartesian(
        [
          lines([
            { name: 'nonlinear pendulum', x: nl.t, y: deg(nl.y), colour: tokens.tab0 },
            { name: 'linearisation', x: lin.t, y: deg(lin.y), colour: tokens.tab1, dash: 'dashed' },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'time t (s)', limits: [0, T_END] },
          y: { label: 'angle θ (degrees)', limits: [-180, 180] },
        },
      )
    },
    [nl, lin, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Where the linear pendulum stops being accurate"
      caption="The damped pendulum released from rest at angle $\theta_0$, simulated with the full $\sin\theta$ (solid) and with its linearisation about the hanging equilibrium, $\sin\theta \approx \theta$ (dashed). Drag the starting point on the vertical axis or use the slider. Below about 20° the curves are indistinguishable. At larger angles the true pendulum swings more slowly than the linear model predicts, so the two drift out of phase; the linear period $2\pi/3.12 \approx 2.0$ s does not depend on amplitude, the true one does."
      controls={
        <NumberField
          label="initial angle θ₀ (degrees)"
          value={values.theta0}
          onChange={(v) => set({ theta0: v })}
          min={2}
          max={175}
          integer
          format={(v) => `${v}°`}
        />
      }
      readouts={[{ label: 'largest gap over 8 s', value: `${formatNumber(maxError)}°` }]}
    >
      <ResponsiveChart
        aspect={2}
        narrowAspect={1.4}
        build={build}
        overlay={
          <DraggablePoints
            points={[[0, values.theta0]]}
            labels={['θ₀']}
            colour={tokens.tab2}
            constrain={KEEP_THETA0}
            onChange={(pts) => {
              const p = pts[0]
              if (p !== undefined) set({ theta0: p[1] })
            }}
          />
        }
      />
    </FigureFrame>
  )
}
