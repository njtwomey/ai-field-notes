import { useCallback, useMemo, useState } from 'react'
import { type Curve, cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggablePoints, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { root } from 'omai-engine/numerics/roots'
import { linspace, tensor, toFlat, type Value } from 'omai-engine/tensor'

type Vec = [number, number]
const R = 3.2
const H = 0.4

/** The warp f(x, y) = (x + a sin y, y + a sin x) and its Jacobian. */
const warp = (a: number, [x, y]: Vec): Vec => [x + a * Math.sin(y), y + a * Math.sin(x)]
const jacobian = (a: number, [x, y]: Vec): [[number, number], [number, number]] => [
  [1, a * Math.cos(y)],
  [a * Math.cos(x), 1],
]

/** Inverse of the warp: the root of f(x, y) − (u, v) by omai-engine's Newton solver, started at (u, v). */
function unwarp(a: number, [u, v]: Vec): Vec {
  const residual = (z: Value) => {
    const [x, y] = warp(a, toFlat(z) as Vec)
    return tensor([x - u, y - v])
  }
  const { x } = root(residual, [u, v], { jacobian: (z) => tensor(jacobian(a, toFlat(z) as Vec)) })
  const [px, py] = toFlat(x)
  return [px, py]
}

/**
 * A grid under a smooth warp. Near the chosen point, the image of a small square (orange) is close to the
 * parallelogram spanned by the Jacobian's columns (dashed): the Jacobian is the local linear approximation.
 */
export function Warp() {
  const { values, set } = useParams({ a: 0.6 })
  const [point, setPoint] = useState<Vec>([0.8, 0.4])
  const tokens = useTokens()

  const r = useMemo(() => {
    const grid: Curve[] = []
    const ts = toFlat(linspace(-R, R, 60))
    for (const c of toFlat(linspace(-R, R, 13))) {
      const h = ts.map((t) => warp(values.a, [t, c]))
      const v = ts.map((t) => warp(values.a, [c, t]))
      grid.push({ name: 'warped grid', x: h.map((p) => p[0]), y: h.map((p) => p[1]), colour: tokens.tab0 })
      grid.push({ name: 'warped grid', x: v.map((p) => p[0]), y: v.map((p) => p[1]), colour: tokens.tab0 })
    }
    // The square [x, x+h] × [y, y+h], traced around its edge, and its exact image.
    const edge = toFlat(linspace(0, 1, 20))
    const [x0, y0] = point
    const square: Vec[] = [
      ...edge.map((t): Vec => [x0 + H * t, y0]),
      ...edge.map((t): Vec => [x0 + H, y0 + H * t]),
      ...edge.map((t): Vec => [x0 + H * (1 - t), y0 + H]),
      ...edge.map((t): Vec => [x0, y0 + H * (1 - t)]),
    ]
    const image = square.map((p) => warp(values.a, p))
    const J = jacobian(values.a, point)
    const f0 = warp(values.a, point)
    const corners: Vec[] = [
      [0, 0],
      [H, 0],
      [H, H],
      [0, H],
      [0, 0],
    ]
    const linear = corners.map(([dx, dy]): Vec => [
      f0[0] + J[0][0] * dx + J[0][1] * dy,
      f0[1] + J[1][0] * dx + J[1][1] * dy,
    ])
    const curves: Curve[] = [
      ...grid,
      { name: 'image of the square', x: image.map((p) => p[0]), y: image.map((p) => p[1]), colour: tokens.tab1 },
      {
        name: 'Jacobian approximation',
        x: linear.map((p) => p[0]),
        y: linear.map((p) => p[1]),
        colour: tokens.tab3,
        dash: 'dashed',
      },
    ]
    return { curves, J, det: J[0][0] * J[1][1] - J[0][1] * J[1][0], f0 }
  }, [values.a, point, tokens])

  const build = useCallback(
    (fig: Figure) =>
      cartesian([lines(r.curves)], {
        figure: fig,
        x: { label: 'f₁', limits: [-R - 1, R + 1] },
        y: { label: 'f₂', limits: [-R - 1, R + 1] },
        aspect: 'equal',
      }),
    [r],
  )

  // The handle sits at f(point), in output coordinates; dragging it places the square's corner at the input that maps
  // under the pointer.
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The Jacobian is the local linear map"
      caption="The blue grid is the plane after the warp $f(x, y) = (x + a \sin y, \; y + a \sin x)$. Drag the round handle to move a small square: its exact image is the orange curve, and the Jacobian's parallelogram (dashed) nearly matches it. $\det J$ is the factor by which area is scaled there."
      controls={
        <NumberField
          label="warp strength a"
          value={values.a}
          onChange={(v) => set({ a: v })}
          min={0}
          max={0.95}
          step={0.01}
        />
      }
      readouts={[
        {
          label: 'J',
          value: `[[${formatNumber(r.J[0][0])}, ${formatNumber(r.J[0][1])}], [${formatNumber(r.J[1][0])}, ${formatNumber(r.J[1][1])}]]`,
        },
        { label: 'det J (area scale)', value: formatNumber(r.det) },
      ]}
    >
      <div className="mx-auto w-full max-w-lg">
        <ResponsiveChart
          square
          build={build}
          overlay={
            <DraggablePoints
              points={[r.f0]}
              labels={['square']}
              colour={tokens.tab2}
              onChange={(pts) => {
                const p = pts[0]
                if (p === undefined) return
                const [x, y] = unwarp(values.a, [p[0], p[1]])
                const clamp = (v: number) => Math.min(Math.max(v, -R), R)
                setPoint([clamp(x), clamp(y)])
              }}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
