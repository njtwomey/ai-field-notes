import { useMemo } from 'react'
import { NumberField, useParams } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { ConstrainedExplorer, SensitivityPanel, type ConstrainedProblem } from './ConstrainedExplorer'

/** Maximise xy on the line x + y = c, parametrised by signed distance t from the midpoint (c/2, c/2). */
function problem(c: number): ConstrainedProblem {
  return {
    f: (x, y) => x * y,
    gradF: (x, y) => [y, x],
    gradG: () => [1, 1],
    curve: (t) => [c / 2 + t / Math.SQRT2, c / 2 - t / Math.SQRT2],
    tRange: [-4.5, 4.5],
    xRange: [-1.5, 6.5],
    yRange: [-1.5, 6.5],
    levels: [-4, -1, 1, 2.25, 4, 6.25, 9, 12.25],
    goal: 'max',
  }
}

const optimum = (c: number) => (c * c) / 4
const multiplier = (c: number) => c / 2
const C = { min: 1, max: 6, step: 0.1 }

export function LargestRectangle() {
  const { values, set } = useParams({ t: 1.5, c: 4 })
  const p = useMemo(() => problem(values.c), [values.c])
  return (
    <ConstrainedExplorer
      t={values.t}
      onT={(t) => set({ t })}
      tStep={0.01}
      controls={<NumberField label="half-perimeter c" value={values.c} onChange={(c) => set({ c })} {...C} />}
      problem={p}
      title="Maximise $xy$ on $x + y = c$"
      caption="Left: hyperbolas $xy = \text{const}$ (grey), the line $x + y = c$, and the arrow of $\nabla f = (y, x)$ against the line's normal $(1, 1)$. Drag the point along the line. Right, top: the area $xy$ along the line. Right, bottom: the largest area $f^*(c) = c^2/4$ against $c$; drag the vertical line or use the slider. The dashed tangent has slope $\lambda = c/2$, the extra area per unit of extra half-perimeter."
      xLabel="x"
      yLabel="y"
      tLabel="position t along the line"
      tSymbol="t"
      fLabel="xy"
      readout={() => [
        { label: 'optimum (c/2, c/2)', value: `(${formatNumber(values.c / 2)}, ${formatNumber(values.c / 2)})` },
        { label: 'f*(c) = c²/4', value: formatNumber(optimum(values.c)) },
        { label: 'λ* = c/2', value: formatNumber(multiplier(values.c)) },
      ]}
      profileHeight={220}
      extra={
        <SensitivityPanel
          param={{ value: values.c, ...C, set: (c) => set({ c }) }}
          optimum={optimum}
          multiplier={multiplier}
          xLabel="half-perimeter c"
          symbol="c"
          yLabel="f*(c)"
        />
      }
    />
  )
}
