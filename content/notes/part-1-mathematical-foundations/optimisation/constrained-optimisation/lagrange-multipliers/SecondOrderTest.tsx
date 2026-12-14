import { useMemo } from 'react'
import { NumberField, useParams } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { ConstrainedExplorer, type ConstrainedProblem } from './ConstrainedExplorer'

const DEG = Math.PI / 180

/** Minimise x² + a·y² on the unit circle. The stationary points are (±1, 0) with λ = 1 and (0, ±1) with λ = a. */
function problem(a: number): ConstrainedProblem {
  return {
    f: (x, y) => x * x + a * y * y,
    gradF: (x, y) => [2 * x, 2 * a * y],
    gradG: (x, y) => [2 * x, 2 * y],
    curve: (deg) => [Math.cos(deg * DEG), Math.sin(deg * DEG)],
    tRange: [0, 360],
    closed: true,
    xRange: [-2, 2],
    yRange: [-2, 2],
    goal: 'min',
  }
}

const verdict = (q: number) => (q > 1e-9 ? 'minimum' : q < -1e-9 ? 'maximum' : 'test inconclusive')

export function SecondOrderTest() {
  const { values: state, set } = useParams({ t: 40, a: 0.4 })
  const p = useMemo(() => problem(state.a), [state.a])
  // Curvature of the Lagrangian along the tangent, and the bordered-Hessian determinant, at each pair of points.
  const onX = 2 * (state.a - 1)
  const onY = 2 * (1 - state.a)
  return (
    <ConstrainedExplorer
      t={state.t}
      onT={(t) => set({ t })}
      tStep={0.5}
      controls={
        <NumberField label="coefficient a" value={state.a} onChange={(a) => set({ a })} min={-1} max={3} step={0.05} />
      }
      problem={p}
      title="The second-order test: curvature of the Lagrangian along the constraint"
      caption="Left: contours of $f(x, y) = x^2 + a y^2$ (grey), the unit circle, and the arrow of $\nabla f$ against the circle's normal. Drag the point around the circle and set $a$ with the slider. For $0 < a < 1$, $f$ is convex, yet $(\pm 1, 0)$ is a constrained maximum: the curvature of the circle outweighs that of $f$. At $a = 1$, $f$ is constant on the circle and every point is stationary."
      xLabel="x"
      yLabel="y"
      tLabel="angle θ (degrees)"
      tSymbol="θ"
      fLabel="f"
      formatT={(v) => `${formatNumber(v)}°`}
      readout={() => [
        {
          label: 'at (±1, 0): λ = 1, vᵀ∇²ℒv = 2(a − 1)',
          value: `${formatNumber(onX)}, det H̄ = ${formatNumber(-8 * (state.a - 1))}: ${verdict(onX)}`,
        },
        {
          label: 'at (0, ±1): λ = a, vᵀ∇²ℒv = 2(1 − a)',
          value: `${formatNumber(onY)}, det H̄ = ${formatNumber(8 * (state.a - 1))}: ${verdict(onY)}`,
        },
      ]}
    />
  )
}
