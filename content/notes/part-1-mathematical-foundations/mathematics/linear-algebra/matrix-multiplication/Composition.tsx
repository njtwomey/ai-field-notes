import { useCallback, useMemo } from 'react'
import { cartesian, type Curve, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'

type Vec = [number, number]
type Mat = [[number, number], [number, number]]
const R = 3.5
const f = formatNumber

const mul = (p: Mat, q: Mat): Mat => [
  [p[0][0] * q[0][0] + p[0][1] * q[1][0], p[0][0] * q[0][1] + p[0][1] * q[1][1]],
  [p[1][0] * q[0][0] + p[1][1] * q[1][0], p[1][0] * q[0][1] + p[1][1] * q[1][1]],
]
const apply = (m: Mat, v: Vec): Vec => [m[0][0] * v[0] + m[0][1] * v[1], m[1][0] * v[0] + m[1][1] * v[1]]
const show = (m: Mat) => `[[${f(m[0][0])}, ${f(m[0][1])}], [${f(m[1][0])}, ${f(m[1][1])}]]`

/** An asymmetric letter F, so that reflections and rotations are visible. */
const F: Vec[] = [
  [0, 0],
  [0, 2],
  [1.2, 2],
  [1.2, 1.6],
  [0.4, 1.6],
  [0.4, 1.2],
  [1, 1.2],
  [1, 0.8],
  [0.4, 0.8],
  [0.4, 0],
  [0, 0],
]

const trace = (m: Mat) => {
  const pts = F.map((p) => apply(m, p))
  return { x: pts.map((p) => p[0]), y: pts.map((p) => p[1]) }
}

/** AB and BA applied to the same shape, for a rotation A and a stretch-and-shear B. */
export function Composition() {
  const tk = useTokens()
  const { values: state, set } = useParams({ angle: 60, stretch: 1.5, shear: 0.5 })

  const r = useMemo(() => {
    const t = (state.angle * Math.PI) / 180
    const A: Mat = [
      [Math.cos(t), -Math.sin(t)],
      [Math.sin(t), Math.cos(t)],
    ]
    const B: Mat = [
      [state.stretch, state.shear],
      [0, 1],
    ]
    const AB = mul(A, B)
    const BA = mul(B, A)
    const curves: Curve[] = [
      {
        name: 'shape',
        ...trace([
          [1, 0],
          [0, 1],
        ]),
        colour: tk.tab0,
        dash: 'dashed',
      },
      { name: 'A B (B first, then A)', ...trace(AB), colour: tk.tab1 },
      { name: 'B A (A first, then B)', ...trace(BA), colour: tk.tab2 },
    ]
    const gap = Math.max(...AB.flat().map((v, i) => Math.abs(v - BA.flat()[i])))
    return { A, B, AB, BA, gap, curves }
  }, [state.angle, state.stretch, state.shear, tk])

  const build = useCallback(
    (fig: Figure) =>
      cartesian([lines(r.curves)], {
        figure: fig,
        aspect: 'equal',
        x: { label: 'x₁', limits: [-R, R] },
        y: { label: 'x₂', limits: [-R, R] },
      }),
    [r],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Order matters"
      controls={
        <>
          <NumberField
            label="rotation angle of A (degrees)"
            value={state.angle}
            onChange={(angle) => set({ angle })}
            min={-180}
            max={180}
            step={5}
          />
          <NumberField
            label="stretch of B"
            value={state.stretch}
            onChange={(stretch) => set({ stretch })}
            min={0.25}
            max={2}
            step={0.05}
          />
          <NumberField
            label="shear of B"
            value={state.shear}
            onChange={(shear) => set({ shear })}
            min={-1}
            max={1}
            step={0.05}
          />
        </>
      }
      caption="$A$ rotates by the chosen angle. $B$ stretches the first coordinate and shears. The dashed letter F is the input. $AB$ applies $B$ first and then $A$; $BA$ applies them the other way round. The two images differ unless the angle is a multiple of $180^\circ$ or $B$ is the identity (stretch 1, shear 0), the only cases here in which the two maps commute."
      readouts={[
        { label: 'A B', value: show(r.AB) },
        { label: 'B A', value: show(r.BA) },
        { label: 'largest entry difference', value: f(r.gap) },
      ]}
    >
      {/* Equal-aspect charts take their height from their width; keep square plots a readable size. */}
      <div className="mx-auto w-full max-w-lg">
        <ResponsiveChart square build={build} />
      </div>
    </FigureFrame>
  )
}
