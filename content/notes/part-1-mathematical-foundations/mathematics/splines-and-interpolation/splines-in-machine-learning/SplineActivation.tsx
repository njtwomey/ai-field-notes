import { useCallback, useMemo, useState } from 'react'
import { cartesian, type Curve, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  alongAxis,
  chain,
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { bsplineBasis, extendKnots, grevilleAbscissae, silu } from 'omai-engine/nn'
import { bspline, makeLsqSpline } from 'omai-engine/numerics/interpolate'
import { item, toArray, toFlat } from 'omai-engine/tensor'

type Degree = 1 | 3

const DEGREES: { value: Degree; label: string }[] = [
  { value: 1, label: 'linear' },
  { value: 3, label: 'cubic' },
]
const GRID = Array.from({ length: 201 }, (_, i) => -1 + i / 100)
const SILU = toFlat(silu(GRID))

/** Uniform knots on [-1, 1] with G intervals, extended by k knots beyond each end, as on a KAN edge. */
const knots = (G: number, k: number): number[] =>
  toFlat(
    extendKnots(
      Array.from({ length: G - 1 }, (_, i) => -1 + (2 * (i + 1)) / G),
      -1,
      1,
      k,
      'extended',
    ),
  )

/** A spline activation: its grid size, degree and coefficients. */
type Shape = { grid: number; degree: Degree; coefs: number[] }

/** Least-squares coefficients on a new grid or degree for the spline `from`, fitted on [-1, 1]: grid extension. */
function refit(from: Shape, grid: number, degree: Degree): number[] {
  const f = toFlat(bspline(knots(from.grid, from.degree), from.coefs, from.degree).evaluate(GRID))
  return toFlat(makeLsqSpline(GRID, f, knots(grid, degree), degree).coefficients)
}

const START: Shape = {
  grid: 5,
  degree: 3,
  coefs: toFlat(grevilleAbscissae(knots(5, 3), 3)).map((x) => 0.8 * Math.sin(3 * x)),
}

/**
 * One learnable activation, phi(x) = w_b silu(x) + sum_i c_i B_i(x), with linear or cubic B-splines on a uniform grid
 * extended beyond [-1, 1]. The coefficients are draggable; a new grid size or degree refits the spline by least squares.
 */
export function SplineActivation() {
  const { values, set } = useParams({ grid: 5, degree: 3 as Degree, wb: 0 })
  const { grid, degree, wb } = values
  const tokens = useTokens()
  // The dragged coefficients with the grid and degree they belong to; a change of either refits them.
  const [fit, setFit] = useState<Shape>(START)
  const coefs = useMemo(
    () => (fit.grid === grid && fit.degree === degree ? fit.coefs : refit(fit, grid, degree)),
    [fit, grid, degree],
  )
  const t = useMemo(() => knots(grid, degree), [grid, degree])
  const xi = useMemo(() => toFlat(grevilleAbscissae(t, degree)), [t, degree])

  const r = useMemo(() => {
    const rows = toArray(bsplineBasis(GRID, t, degree, { boundary: 'extended' })) as number[][]
    const spline = rows.map((row) => row.reduce((s, b, i) => s + b * (coefs[i] ?? 0), 0))
    const phi = spline.map((v, i) => v + wb * (SILU[i] ?? 0))
    const basis = coefs.map((_, j) => rows.map((row) => row[j] ?? 0))
    return { spline, phi, basis }
  }, [t, degree, coefs, wb])

  // The outer coefficients sit beyond [-1, 1] on the extended grid, so the axis shows them too.
  const xRange = useMemo((): [number, number] => [(xi[0] ?? -1) - 0.1, (xi[xi.length - 1] ?? 1) + 0.1], [xi])

  const buildTop = useCallback(
    (fig: Figure) => {
      const curves: Curve[] = [
        { name: 'coefficients $(\\xi_i, c_i)$', x: xi, y: coefs, colour: tokens.muted, dash: 'dashed' },
        { name: '$\\phi(x)$', x: GRID, y: r.phi, colour: tokens.tab0 },
      ]
      if (wb > 0) curves.push({ name: 'spline part', x: GRID, y: r.spline, colour: tokens.tab1, dash: 'dashed' })
      return cartesian([lines(curves)], {
        figure: fig,
        x: { label: '$x$', limits: xRange },
        y: { label: '$\\phi(x)$', limits: [-2, 2] },
      })
    },
    [xi, xRange, coefs, r, wb, tokens],
  )

  const buildBasis = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(
            r.basis.map((y, j): Curve => ({
              ...(j === 0 ? { name: 'B-splines' } : {}),
              x: GRID,
              y,
              colour: tokens.muted,
            })),
          ),
        ],
        {
          figure: fig,
          x: { label: '$x$', limits: xRange },
          y: { label: '$B_i(x)$', limits: [0, 1] },
        },
      ),
    [r, xRange, tokens],
  )

  const handlePoints = useMemo(() => xi.map((x, i): [number, number] => [x, coefs[i] ?? 0]), [xi, coefs])

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A learnable spline activation"
      caption="Each green point is one coefficient $c_i$, drawn at its Greville abscissa $\xi_i$ (for cubic splines the outermost lie beyond $[-1, 1]$, on the extended grid); drag it up or down to reshape $\phi$. Only the $k + 1$ grid intervals under its B-spline move: four for cubic splines, two for linear ones. Linear splines give the piecewise-linear activations of deep spline networks; with an even $G$, setting the coefficients to $\max(0, \xi_i)$ gives a ReLU. Change the grid size $G$ or the degree: the spline is refitted by least squares, which is how a KAN extends the grid of a trained edge. Raise the base weight to add the SiLU term that a KAN keeps beside the spline."
      controls={
        <>
          <NumberField
            label="Grid intervals $G$"
            value={grid}
            onChange={(v) => set({ grid: v })}
            min={2}
            max={16}
            step={1}
            integer
            ladder={[3, 4, 5, 8, 16]}
          />
          <Choice label="degree $k$" value={degree} options={DEGREES} onChange={(v) => set({ degree: v })} />
          <NumberField
            label="Base weight $w_b$ on SiLU"
            value={wb}
            onChange={(v) => set({ wb: v })}
            min={0}
            max={1}
            step={0.05}
          />
        </>
      }
      readouts={[
        { label: 'spline coefficients $G + k$', value: String(grid + degree) },
        { label: 'parameters per KAN edge', value: String(grid + degree + 2) },
        {
          label: '$\\phi(0)$',
          value: formatNumber(item(bspline(t, coefs, degree).evaluate(0))),
        },
      ]}
    >
      <div className="flex flex-col gap-2">
        <ResponsiveChart
          aspect={2.6}
          narrowAspect={1.5}
          build={buildTop}
          overlay={
            <DraggablePoints
              points={handlePoints}
              labels={handlePoints.map((_, i) => `c${i}`)}
              colour={tokens.tab2}
              constrainEach={(i) => chain(alongAxis('y', xi[i] ?? 0), inBox(xRange, [-2, 2]))}
              onChange={(pts) => {
                const i = pts.findIndex((p, j) => p !== handlePoints[j])
                const p = pts[i]
                if (p !== undefined) setFit({ grid, degree, coefs: coefs.map((v, j) => (j === i ? p[1] : v)) })
              }}
            />
          }
        />
        <ResponsiveChart aspect={4.5} narrowAspect={2.6} build={buildBasis} />
      </div>
    </FigureFrame>
  )
}
