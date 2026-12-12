/**
 * Layers that draw a grid task on a cartesian chart, in cell units (cell (x, y) centred on (x, y), y up): the value of
 * each cell as colour, walls, traps, the start and the goal, the greedy policy as arrows and a route as a chain of
 * arrows. Data coordinates are cells, so draggable handles and clicks on the chart read cells directly.
 */
import palette from '@design/palette.json'
import { heatmap, type Layer, lines, points, polygons, vectorField } from 'omai-render/charts'
import type { Tokens } from 'omai-render/theme'
import type { CellKind } from './grid-model'

/** The move of each action (up, right, down, left) in cell units. */
const MOVES: readonly (readonly [number, number])[] = [
  [0, 1],
  [1, 0],
  [0, -1],
  [-1, 0],
]

export type GridLayerOptions = {
  readonly width: number
  readonly height: number
  readonly kinds: readonly CellKind[]
  /** A value per cell, drawn as colour (walls stay blank). */
  readonly values?: ArrayLike<number>
  readonly range?: readonly [number, number]
  readonly label?: string
  /** An action per cell (−1: no arrow). */
  readonly policy?: ArrayLike<number>
  /** Cells visited in order, drawn as a chain of arrows. */
  readonly route?: readonly number[]
}

/** The cell's square, inset by `inset`. */
function square(x: number, y: number, inset = 0): [number, number][] {
  const lo = 0.5 - inset
  return [
    [x - lo, y - lo],
    [x + lo, y - lo],
    [x + lo, y + lo],
    [x - lo, y + lo],
  ]
}

/** The axis options of a grid chart: one unit per cell, no ticks. */
export function gridAxes(width: number, height: number) {
  return {
    aspect: 'equal' as const,
    x: { limits: [-0.5, width - 0.5] as [number, number], show: false, splitLine: false },
    y: { limits: [-0.5, height - 0.5] as [number, number], show: false, splitLine: false },
  }
}

/** The layers of a grid: values, cell edges, walls and traps, policy arrows, a route and the S, G, T marks. */
export function gridLayers(t: Tokens, o: GridLayerOptions): Layer[] {
  const { width, height, kinds } = o
  const xy = (s: number): [number, number] => [s % width, Math.floor(s / width)]
  const layers: Layer[] = []
  if (o.values) {
    const v = o.values
    const z = Array.from({ length: height }, (_, y) =>
      Array.from({ length: width }, (_, x) => (kinds[y * width + x] === 'wall' ? Number.NaN : v[y * width + x])),
    )
    layers.push(
      heatmap(z, {
        x: Array.from({ length: width }, (_, i) => i),
        y: Array.from({ length: height }, (_, i) => i),
        smooth: 'cells',
        ramp: palette.sequential,
        ...(o.range ? { range: o.range } : {}),
        ...(o.label ? { label: o.label } : {}),
        opacity: 0.7,
      }),
    )
  }
  // Cell edges as one curve (a heatmap paints its cells opaquely).
  const ex: number[] = []
  const ey: number[] = []
  for (let x = 0; x <= width; x++) (ex.push(x - 0.5, x - 0.5, Number.NaN), ey.push(-0.5, height - 0.5, Number.NaN))
  for (let y = 0; y <= height; y++) (ex.push(-0.5, width - 0.5, Number.NaN), ey.push(y - 0.5, y - 0.5, Number.NaN))
  layers.push(lines([{ x: ex, y: ey, colour: t.grid, width: 1 }]))
  const walls = kinds.flatMap((k, s) => (k === 'wall' ? [s] : []))
  const traps = kinds.flatMap((k, s) => (k === 'trap' ? [s] : []))
  const shapes = [
    ...walls.map((s) => ({
      name: 'wall',
      points: square(...xy(s)),
      colour: t.fgSecondary,
      opacity: 0.85,
      edges: false,
    })),
    ...traps.map((s) => ({ name: 'trap', points: square(...xy(s), 0.08), colour: t.tab7, opacity: 0.3, edges: true })),
  ]
  if (shapes.length > 0) layers.push(polygons(shapes))
  if (o.policy) {
    const p = o.policy
    const arrows = kinds.flatMap((k, s) => {
      const a = p[s]
      if (k === 'wall' || !(a >= 0 && a < 4)) return []
      const [x, y] = xy(s)
      const [dx, dy] = MOVES[a]
      return [
        {
          from: [x - 0.28 * dx, y - 0.28 * dy] as [number, number],
          to: [x + 0.28 * dx, y + 0.28 * dy] as [number, number],
          magnitude: 1,
        },
      ]
    })
    if (arrows.length > 0) layers.push(vectorField(arrows, { colour: t.fg, head: 6, width: 1.4 }))
  }
  if (o.route && o.route.length > 1) {
    const r = o.route
    const arrows = r.slice(1).map((s, i) => {
      const [x0, y0] = xy(r[i])
      const [x1, y1] = xy(s)
      return { from: [x0, y0] as [number, number], to: [x1, y1] as [number, number], magnitude: 1 }
    })
    layers.push(vectorField(arrows, { colour: t.tab1, head: 7, width: 2.2 }))
  }
  const marks = kinds.flatMap((k, s) => (k === 'start' || k === 'goal' || k === 'trap' ? [s] : []))
  if (marks.length > 0)
    layers.push(
      points([
        {
          x: marks.map((s) => xy(s)[0]),
          y: marks.map((s) => xy(s)[1]),
          labels: marks.map((s) => (kinds[s] === 'start' ? 'S' : kinds[s] === 'goal' ? 'G' : 'T')),
          labelPosition: 'inside',
          labelColour: t.fg,
          labelWeight: 'bold',
          symbol: 'none',
        },
      ]),
    )
  return layers
}
