import { lines, points, type Layer } from 'omai-render/charts'
import type { Tokens } from 'omai-render/theme'
import type { Point } from './solver'

/** The plotting window shared by the figures: every point of the example with room for the margins. */
export const BOX = { x: [0, 5] as [number, number], y: [0, 4] as [number, number] }

/** The part of the line wᵀx + b = c inside the plotting window, or nothing if the line misses it. */
export function clipLine(w: Point, b: number, c: number): { x: number[]; y: number[] } {
  const [x0, x1] = BOX.x
  const [y0, y1] = BOX.y
  const pts: Point[] = []
  const eps = 1e-9
  if (Math.abs(w[1]) > 1e-12) {
    for (const x of BOX.x) {
      const y = (c - b - w[0] * x) / w[1]
      if (y >= y0 - eps && y <= y1 + eps) pts.push([x, y])
    }
  }
  if (Math.abs(w[0]) > 1e-12) {
    for (const y of BOX.y) {
      const x = (c - b - w[1] * y) / w[0]
      if (x >= x0 - eps && x <= x1 + eps) pts.push([x, y])
    }
  }
  pts.sort((p, q) => p[0] - q[0] || p[1] - q[1])
  return pts.length >= 2 ? { x: [pts[0][0], pts.at(-1)![0]], y: [pts[0][1], pts.at(-1)![1]] } : { x: [], y: [] }
}

/** The points of each class: class −1 as circles in slot 0, class +1 as squares in slot 1 (one set per class). */
export function classPoints(x: Point[], y: number[], t: Tokens): Layer {
  const of = (s: number) => x.filter((_, i) => (y[i] > 0 ? 1 : -1) === s)
  const neg = of(-1)
  const pos = of(1)
  return points([
    { name: 'class −1', x: neg.map((p) => p[0]), y: neg.map((p) => p[1]), colour: t.tab0 },
    { name: 'class +1', x: pos.map((p) => p[0]), y: pos.map((p) => p[1]), colour: t.tab1, symbol: 'rect' },
  ])
}

/** The boundary wᵀx + b = 0 and the margins wᵀx + b = ±1 (none while w = 0), then the points coloured by class. */
export function svmLayers(x: Point[], y: number[], w: Point, b: number, t: Tokens): Layer[] {
  if (Math.hypot(w[0], w[1]) < 1e-9) return [classPoints(x, y, t)]
  return [
    lines([
      { name: 'f = 0', ...clipLine(w, b, 0), colour: t.fg, width: 2 },
      { name: 'f = +1', ...clipLine(w, b, 1), colour: t.tab1, dash: 'dashed' },
      { name: 'f = −1', ...clipLine(w, b, -1), colour: t.tab0, dash: 'dashed' },
    ]),
    classPoints(x, y, t),
  ]
}

/**
 * Each point's slack as a segment to its own margin line, along the normal w: moving x by y ξ w/‖w‖² raises y f(x) by
 * ξ, to exactly 1. Segments of points inside the margin (0 < ξ ≤ 1) and misclassified points (ξ > 1) are separate
 * curves; NaN breaks a line between segments.
 */
export function slackLayers(x: Point[], y: number[], w: Point, b: number, t: Tokens): Layer[] {
  const n2 = w[0] * w[0] + w[1] * w[1]
  const inside = { x: [] as number[], y: [] as number[] }
  const across = { x: [] as number[], y: [] as number[] }
  if (n2 < 1e-12) return []
  x.forEach((p, s) => {
    const xi = Math.max(0, 1 - y[s] * (w[0] * p[0] + w[1] * p[1] + b))
    if (xi < 1e-9) return
    const to: Point = [p[0] + (y[s] * xi * w[0]) / n2, p[1] + (y[s] * xi * w[1]) / n2]
    const seg = xi > 1 + 1e-9 ? across : inside
    seg.x.push(p[0], to[0], NaN)
    seg.y.push(p[1], to[1], NaN)
  })
  const curves = [
    ...(inside.x.length ? [{ name: 'slack (inside)', ...inside, colour: t.tab2, width: 2 }] : []),
    ...(across.x.length ? [{ name: 'slack (misclassified)', ...across, colour: t.tab3, width: 2 }] : []),
  ]
  return curves.length ? [lines(curves)] : []
}

/** A number as a short fraction when it is one (1/4, −9/4, 5/4), otherwise to three decimals. */
export function exact(v: number): string {
  if (!Number.isFinite(v)) return String(v)
  for (const d of [1, 2, 4, 8, 16, 32, 3, 5, 6, 10]) {
    const n = Math.round(v * d)
    if (Math.abs(v * d - n) < 1e-7 * d) {
      const s = n < 0 ? '−' : ''
      return d === 1 ? `${s}${Math.abs(n)}` : `${s}${Math.abs(n)}/${d}`
    }
  }
  return (v < 0 ? '−' : '') + Math.abs(v).toFixed(3)
}
