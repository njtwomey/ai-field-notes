import { useCallback, useMemo, useState } from 'react'
import { cartesian, type Curve, lines, points, vectorField } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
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
import { pinv } from 'omai-engine/numerics/linalg'
import { toFlat } from 'omai-engine/tensor'

type Vec = [number, number]
const R = 4
const keep = chain(onGrid(0.05), inBox([-3, 3], [-3, 3]))

/** One equation in two unknowns, a₁x₁ + a₂x₂ = b: a line of solutions, of which A⁺b is the closest to the origin. */
export function MinimumNorm() {
  const [a, setA] = useState<Vec>([1, 2])
  const { values: state, set } = useParams({ b: 3 })
  const tk = useTokens()

  const r = useMemo(() => {
    const n2 = a[0] * a[0] + a[1] * a[1]
    // A = [a₁ a₂] has A⁺ = aᵀ/‖a‖², unless a = 0, when A⁺ = 0 (omai-engine's pinv).
    const pinvA = toFlat(pinv([a])) as Vec
    const x: Vec = [pinvA[0] * state.b, pinvA[1] * state.b]
    const curves: Curve[] = []
    if (n2 > 0) {
      const d: Vec = [-a[1] / Math.sqrt(n2), a[0] / Math.sqrt(n2)]
      const T = 20
      curves.push({
        name: 'solutions of a₁x₁ + a₂x₂ = b',
        x: [x[0] - T * d[0], x[0] + T * d[0]],
        y: [x[1] - T * d[1], x[1] + T * d[1]],
        colour: tk.tab0,
      })
    }
    curves.push({ name: 'shortest path to the line', x: [0, x[0]], y: [0, x[1]], colour: tk.tab1, dash: 'dashed' })
    return { pinv: pinvA, x, curves, solvable: n2 > 0 || state.b === 0 }
  }, [a, state.b, tk])

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(r.curves),
          points([{ name: 'minimum-norm solution A⁺b', x: [r.x[0]], y: [r.x[1]], colour: tk.fg, size: 10 }]),
          vectorField([{ from: [0, 0], to: a, magnitude: 1 }], { colour: tk.fg, head: 10, width: 2 }),
          points([{ x: [a[0]], y: [a[1]], labels: ['a'], symbol: 'none', labelOffset: [6, -10] }]),
        ],
        { figure: fig, aspect: 'equal', x: { label: 'x₁', limits: [-R, R] }, y: { label: 'x₂', limits: [-R, R] } },
      ),
    [r, a, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The solution closest to the origin"
      controls={
        <NumberField
          label="right-hand side b"
          value={state.b}
          onChange={(b) => set({ b })}
          min={-6}
          max={6}
          step={0.1}
        />
      }
      caption="One equation in two unknowns has a line of solutions. Drag the tip of the arrow $a$ to change the coefficients, and set $b$ with the slider. The pseudoinverse picks the solution $A^+b$ nearest the origin; the dashed path to it meets the line at a right angle, so $A^+b$ is parallel to $a$. Shrink $a$ towards zero and $A^+b$ runs off to infinity; at $a = 0$ exactly, $A^+ = 0$ and $A^+b$ jumps back to the origin."
      readouts={[
        { label: 'A⁺', value: `(${formatNumber(r.pinv[0])}, ${formatNumber(r.pinv[1])})ᵀ` },
        { label: 'A⁺b', value: `(${formatNumber(r.x[0])}, ${formatNumber(r.x[1])})` },
        { label: '‖A⁺b‖', value: formatNumber(Math.hypot(...r.x)) },
        { label: 'exact solution exists', value: r.solvable ? 'yes' : 'no' },
      ]}
    >
      <div className="mx-auto w-full max-w-lg">
        <ResponsiveChart
          square
          build={build}
          overlay={
            <DraggablePoints
              points={[a]}
              onChange={([p]) => setA([p[0], p[1]])}
              constrain={keep}
              colour={tk.tab2}
              labels={['a']}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
