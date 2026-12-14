import { useMemo } from 'react'
import { NumberField, useParams } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { ConstrainedExplorer, SensitivityPanel, type ConstrainedProblem } from './ConstrainedExplorer'

const SQRT5 = Math.sqrt(5)

/** Minimise x² + y² on the line x + 2y = c. The line is parametrised by signed distance t from its closest point. */
function problem(c: number): ConstrainedProblem {
  return {
    f: (x, y) => x * x + y * y,
    gradF: (x, y) => [2 * x, 2 * y],
    gradG: () => [1, 2],
    curve: (t) => [c / 5 + (2 * t) / SQRT5, (2 * c) / 5 - t / SQRT5],
    tRange: [-4, 4],
    xRange: [-2, 5],
    yRange: [-2, 4],
    levels: [0.5, 2, 4.5, 8, 12.5, 18],
    goal: 'min',
  }
}

const optimum = (c: number) => (c * c) / 5
const multiplier = (c: number) => (2 * c) / 5
const C = { min: 0.5, max: 8, step: 0.1 }

export function ClosestPointOnLine() {
  const { values, set } = useParams({ t: -1.5, c: 5 })
  const p = useMemo(() => problem(values.c), [values.c])
  return (
    <ConstrainedExplorer
      t={values.t}
      onT={(t) => set({ t })}
      tStep={0.01}
      controls={<NumberField label="constraint level c" value={values.c} onChange={(c) => set({ c })} {...C} />}
      problem={p}
      title="The closest point on a line, and the multiplier as a slope"
      caption="Left: circles $x^2 + y^2 = \text{const}$ (grey), the line $x + 2y = c$, and the arrow of $\nabla f$ against the line's normal $(1, 2)$. Drag the point along the line, or set its position $t$. Right, top: $f$ along the line. Right, bottom: the optimal value $f^*(c) = c^2/5$ against the level $c$; drag the vertical line or use the slider to move the constraint. The dashed tangent has slope $\lambda = 2c/5$, the multiplier at the optimum."
      xLabel="x"
      yLabel="y"
      tLabel="position t along the line"
      tSymbol="t"
      fLabel="f"
      readout={() => [
        { label: 'optimum (c/5, 2c/5)', value: `(${formatNumber(values.c / 5)}, ${formatNumber((2 * values.c) / 5)})` },
        { label: 'f*(c) = c²/5', value: formatNumber(optimum(values.c)) },
        { label: 'λ* = 2c/5', value: formatNumber(multiplier(values.c)) },
      ]}
      profileHeight={220}
      extra={
        <SensitivityPanel
          param={{ value: values.c, ...C, set: (c) => set({ c }) }}
          optimum={optimum}
          multiplier={multiplier}
          xLabel="constraint level c"
          symbol="c"
          yLabel="f*(c)"
        />
      }
    />
  )
}
