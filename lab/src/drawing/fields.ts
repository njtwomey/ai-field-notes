/**
 * Planar fields sampled on grids for drawing: direction and slope fields (omai-render's `fieldArrows`), contours and
 * level sets (omai-engine's marching squares, `contourLines`) and nullclines (omai-engine's `nullclines`), returned
 * as segments. A field is an omai-engine ODE vector field `(t, y) => dy/dt` on states `[2]`.
 */

import { nullclines as fieldNullclines } from 'omai-engine/dynamics'
import type { OdeVectorField } from 'omai-engine/dynamics/ode'
import { contourLines } from 'omai-engine/numerics/geometry'
import { fromStorage, linspace, type Tensor, type TensorLike, tensor, toFlat } from 'omai-engine/tensor'
import { fieldArrows } from 'omai-render/charts'

/** A rectangle and how many grid points (or cells) along each side. */
export type Grid2 = { x: readonly [number, number]; y: readonly [number, number]; nx: number; ny: number }

/** A planar vector field: omai-engine's ODE field on states `[2]` (the time is ignored). */
export type VectorField = OdeVectorField

/** A scalar field on the plane. */
export type ScalarField = (x: number, y: number) => number

/** Line segments: `start` and `end` are k × 2 matrices of points. */
export type Segments = { start: Tensor; end: Tensor }

/** A planar vector field sampled on a grid. Matrices are ny × nx: entry [i, j] is at (x_j, y_i), as heatmaps lay out. */
export type FieldSample = { x: Tensor; y: Tensor; u: Tensor; v: Tensor; magnitude: Tensor }

const matrix = (values: readonly number[], rows: number, cols: number): Tensor =>
  fromStorage(Float64Array.from(values), [rows, cols], 'float64')

/** The field's value at (x, y) as two numbers. */
const at = (f: VectorField, x: number, y: number): [number, number] => {
  const r = toFlat(f(0, tensor([x, y])))
  if (r.length !== 2) throw new Error('fields: the field must map ℝ² to ℝ²')
  return [r[0] ?? Number.NaN, r[1] ?? Number.NaN]
}

/** Polylines as segments between consecutive points. */
function segmentsOf(paths: readonly (readonly (readonly [number, number])[])[]): Segments {
  const start: number[] = []
  const end: number[] = []
  for (const path of paths)
    for (let i = 0; i + 1 < path.length; i++) {
      const p = path[i]
      const q = path[i + 1]
      if (p === undefined || q === undefined) continue
      start.push(p[0], p[1])
      end.push(q[0], q[1])
    }
  const k = start.length / 2
  return { start: matrix(start, k, 2), end: matrix(end, k, 2) }
}

/** Samples a planar vector field at every point of an nx × ny grid over the rectangle. */
export function sampleField(f: VectorField, grid: Grid2): FieldSample {
  const { nx, ny } = grid
  const xs = toFlat(linspace(grid.x[0], grid.x[1], nx))
  const ys = toFlat(linspace(grid.y[0], grid.y[1], ny))
  const u: number[] = []
  const v: number[] = []
  const m: number[] = []
  for (const y of ys)
    for (const x of xs) {
      const [a, b] = at(f, x, y)
      u.push(a)
      v.push(b)
      m.push(Math.hypot(a, b))
    }
  return { x: tensor(xs), y: tensor(ys), u: matrix(u, ny, nx), v: matrix(v, ny, nx), magnitude: matrix(m, ny, nx) }
}

/**
 * A direction field: at the centre of each of the nx × ny cells of the grid's rectangle, a segment along f of fixed
 * length `scale` (default 0.7) in cell units, centred on the point, so the picture shows direction only. Lengths are in
 * cell units (omai-render's `fieldArrows` with unit lengths), so segments look equally long whatever the aspect of the
 * axes. Points where f vanishes are skipped. `magnitude` gives ‖f‖ at each segment, e.g. for colouring.
 */
export function directionField(
  f: VectorField,
  grid: Grid2,
  { scale = 0.7 }: { scale?: number } = {},
): Segments & { magnitude: Tensor } {
  const dx = (grid.x[1] - grid.x[0]) / grid.nx
  const dy = (grid.y[1] - grid.y[0]) / grid.ny
  const arrows = fieldArrows((x, y) => at(f, x, y), {
    x: [grid.x[0] + dx / 2, grid.x[1] - dx / 2],
    y: [grid.y[0] + dy / 2, grid.y[1] - dy / 2],
    n: [grid.nx, grid.ny],
    length: 'unit',
    scale,
  })
  const k = arrows.length
  return {
    start: matrix(
      arrows.flatMap((a) => [a.from[0], a.from[1]]),
      k,
      2,
    ),
    end: matrix(
      arrows.flatMap((a) => [a.to[0], a.to[1]]),
      k,
      2,
    ),
    magnitude: tensor(arrows.map((a) => a.magnitude)),
  }
}

/**
 * The slope field of a scalar ODE x′ = g(t, x): the direction field of (1, g(t, x)) on a (t, x) grid (solutions run
 * left to right).
 */
export function slopeField(g: (t: number, x: number) => number, grid: Grid2, options: { scale?: number } = {}) {
  return directionField(
    (_t, p) => {
      const [t, x] = toFlat(p)
      return tensor([1, g(t ?? Number.NaN, x ?? Number.NaN)])
    },
    grid,
    options,
  )
}

/**
 * The segments where a sampled field crosses `level`, by omai-engine's marching squares (`contourLines`): `values` is
 * ny × nx with entry [i, j] at (x_j, y_i).
 */
export function contour(x: readonly number[], y: readonly number[], values: TensorLike, level = 0): Segments {
  return segmentsOf(contourLines(values, level, { x, y }))
}

/** The level set {g = level} of a scalar field on an nx × ny grid, as segments (sampling plus `contour`). */
export function levelSet(g: ScalarField, grid: Grid2, level = 0): Segments {
  const xs = toFlat(linspace(grid.x[0], grid.x[1], grid.nx))
  const ys = toFlat(linspace(grid.y[0], grid.y[1], grid.ny))
  return segmentsOf(
    contourLines(
      ys.map((y) => xs.map((x) => g(x, y))),
      level,
      { x: xs, y: ys },
    ),
  )
}

/**
 * The nullclines of a planar field: for each component i, the curve where f_i(x, y) = 0 (where the flow is vertical
 * for i = 0 and horizontal for i = 1), from omai-engine's `nullclines` on an n × n grid (n the larger of nx and ny).
 * Fixed points lie where they cross.
 */
export function nullclines(f: VectorField, grid: Grid2): [Segments, Segments] {
  const [a = [], b = []] = fieldNullclines(
    f,
    [grid.x[0], grid.x[1]],
    [grid.y[0], grid.y[1]],
    Math.max(grid.nx, grid.ny),
  )
  return [segmentsOf(a), segmentsOf(b)]
}
