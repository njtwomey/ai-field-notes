import { type Layer, points, type Polygon, vectorField } from 'omai-render/charts'
import { formatNumber, type Tokens } from 'omai-render/theme'
import { linspace, toFlat } from 'omai-engine/tensor'

/** Plane geometry shared by the trigonometry figures: arcs, sectors, angle formatting and palette slots. */

export type Vec = [number, number]

export const TAU = 2 * Math.PI

/** An angle in [0, 2π). */
export const wrapPositive = (a: number) => ((a % TAU) + TAU) % TAU

/** An angle in (−π, π]. */
export const wrapSigned = (a: number) => {
  const w = wrapPositive(a)
  return w > Math.PI ? w - TAU : w
}

export const toDegrees = (a: number) => (a * 180) / Math.PI

/** "2.094 rad = 120°". */
export const formatAngle = (a: number) => `${formatNumber(a)} rad = ${formatNumber(toDegrees(a))}°`

/** Evenly spaced values from a to b inclusive. */
export const grid = (a: number, b: number, n: number): number[] => toFlat(linspace(a, b, n))

/** Points on the circle of radius r about c, from angle a0 to a1 (either direction). */
export function arc(r: number, a0: number, a1: number, n = 64, c: Vec = [0, 0]): { x: number[]; y: number[] } {
  const angles = grid(a0, a1, n + 1)
  return { x: angles.map((a) => c[0] + r * Math.cos(a)), y: angles.map((a) => c[1] + r * Math.sin(a)) }
}

/** The full circle of radius r about c. */
export const circle = (r = 1, c: Vec = [0, 0], n = 200) => arc(r, 0, TAU, n, c)

/** A filled circular sector of radius r between angles a0 and a1, centred at c, in a CSS colour. */
export function sector(r: number, a0: number, a1: number, colour: string, opacity = 0.2, c: Vec = [0, 0]): Polygon {
  const { x, y } = arc(r, a0, a1, 96, c)
  return { points: [c, ...x.map((xi, i): Vec => [xi, y[i] ?? 0])], colour, opacity, edges: false }
}

/** A filled polygon through the given points, in a CSS colour. */
export const polygon = (points: Vec[], colour: string, opacity = 0.2): Polygon => ({
  points,
  colour,
  opacity,
  edges: false,
})

/** Visible labels beside handles or points (DraggablePoints labels are aria only). */
export const tags = (at: readonly Vec[], labels: readonly string[], colour: string): Layer =>
  points([
    {
      x: at.map((p) => p[0]),
      y: at.map((p) => p[1]),
      labels,
      symbol: 'none',
      labelOffset: [6, -12],
      labelColour: colour,
    },
  ])

/** An arrow from one point to another in a CSS colour. */
export interface Arrow {
  readonly from: readonly [number, number]
  readonly to: readonly [number, number]
  readonly colour: string
  readonly width?: number
}

/** Arrows as layers, one `vectorField` per arrow so each keeps its colour; zero-length arrows are left out. */
export const arrows = (list: readonly Arrow[]): Layer[] =>
  list
    .filter((a) => Math.hypot(a.to[0] - a.from[0], a.to[1] - a.from[1]) > 1e-9)
    .map((a) =>
      vectorField([{ from: a.from, to: a.to, magnitude: 1 }], { colour: a.colour, width: a.width ?? 2, head: 10 }),
    )

/** The site's palette slot k as a CSS colour, from `useTokens()`. */
export const slotColour = (t: Tokens, k: number): string =>
  [t.tab0, t.tab1, t.tab2, t.tab3, t.tab4, t.tab5, t.tab6, t.tab7][k] ?? t.fg
