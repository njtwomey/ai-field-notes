/** Plain-array helpers for the neural ODE showcase: trails, arrows and per-run arrow scales. */
import type { FieldArrow } from 'omai-render/charts'

/** A polyline of several paths separated by NaN breaks. */
export type Polyline = { x: number[]; y: number[] }

/**
 * Trails of shown points from frame 0 to `frame`, one NaN-broken polyline per group: paths are [frames × P × dim]
 * row-major; `a` and `b` pick the drawn coordinates; `group[i]` is point i's group.
 */
export function trails(
  paths: ArrayLike<number>,
  P: number,
  dim: number,
  frame: number,
  a: number,
  b: number,
  group: ArrayLike<number>,
  groups: number,
): Polyline[] {
  const out: Polyline[] = Array.from({ length: groups }, () => ({ x: [], y: [] }))
  if (frame < 1) return out
  for (let i = 0; i < P; i++) {
    const line = out[group[i] ?? 0]
    if (!line) continue
    for (let f = 0; f <= frame; f++) {
      const p = (f * P + i) * dim
      line.x.push(paths[p + a] ?? Number.NaN)
      line.y.push(paths[p + b] ?? Number.NaN)
    }
    line.x.push(Number.NaN)
    line.y.push(Number.NaN)
  }
  return out
}

/** Coordinates a and b of every shown point at `frame`, as columns. */
export function at(paths: ArrayLike<number>, P: number, dim: number, frame: number, a: number, b: number): Polyline {
  const x: number[] = []
  const y: number[] = []
  for (let i = 0; i < P; i++) {
    const p = (frame * P + i) * dim
    x.push(paths[p + a] ?? Number.NaN)
    y.push(paths[p + b] ?? Number.NaN)
  }
  return { x, y }
}

/** The 95th percentile of arrow lengths over several fields ([g² × 2] each). */
export function typicalLength(fields: readonly ArrayLike<number>[]): number {
  const lengths: number[] = []
  for (const f of fields)
    for (let i = 0; i < f.length / 2; i++) lengths.push(Math.hypot(f[2 * i] ?? 0, f[2 * i + 1] ?? 0))
  lengths.sort((p, q) => p - q)
  return lengths[Math.floor(0.95 * (lengths.length - 1))] || 1
}

/**
 * Arrows of a field on a grid: `xs` and `ys` the axes (x inner, y outer in the field's row-major order), each arrow
 * scaled by `scale` (data units per unit of field) and capped at 0.9 cells; `magnitude` is the field's length there.
 */
export function arrows(
  field: ArrayLike<number>,
  xs: ArrayLike<number>,
  ys: ArrayLike<number>,
  scale: number,
): FieldArrow[] {
  const out: FieldArrow[] = []
  const cell = Math.min(Math.abs((xs[1] ?? 1) - (xs[0] ?? 0)), Math.abs((ys[1] ?? 1) - (ys[0] ?? 0)))
  for (let i = 0; i < ys.length; i++)
    for (let j = 0; j < xs.length; j++) {
      const k = i * xs.length + j
      const fx = field[2 * k] ?? 0
      const fy = field[2 * k + 1] ?? 0
      let u = fx * scale
      let v = fy * scale
      const len = Math.hypot(u, v)
      if (len < 1e-9) continue
      if (len > 0.9 * cell) {
        u *= (0.9 * cell) / len
        v *= (0.9 * cell) / len
      }
      const x0 = xs[j] ?? 0
      const y0 = ys[i] ?? 0
      out.push({ from: [x0, y0], to: [x0 + u, y0 + v], magnitude: Math.hypot(fx, fy) })
    }
  return out
}

/** A row-major g × g array as heatmap rows (row 0 at the bottom). */
export const rows = (v: ArrayLike<number>, g: number, map: (x: number) => number = (x) => x): number[][] =>
  Array.from({ length: g }, (_, i) => Array.from({ length: g }, (__, j) => map(v[i * g + j] ?? Number.NaN)))

/** Every k-th entry and its 1-based iteration, for long curves. */
export function thin(values: ArrayLike<number>, max = 600): Polyline {
  const stride = Math.max(1, Math.floor(values.length / max))
  const x: number[] = []
  const y: number[] = []
  for (let i = 0; i < values.length; i += stride) {
    x.push(i + 1)
    y.push(values[i] ?? Number.NaN)
  }
  return { x, y }
}
