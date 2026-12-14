/**
 * Layers that draw the feature gridworld (`./gridworld`) on a cartesian chart in cell units (cell (x, y) centred on
 * (x, y), y up): a value per cell as colour, the cell edges, outlined cells (mud), text marks (S, G), paths (episodes,
 * drawn as polylines through cell centres with a small offset each so that overlapping episodes stay visible) and
 * policy arrows.
 */
import { heatmap, type Layer, lines, points, polygons, type RampSpec, vectorField } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import type { Tokens } from 'omai-render/theme'
import { MOVES } from './gridworld'

export type GridDraw = {
  readonly width: number
  readonly height: number
  readonly values?: ArrayLike<number>
  readonly range?: readonly [number, number]
  readonly ramp?: RampSpec
  readonly label?: string
  /** Cells drawn with a tinted outline (the mud cells). */
  readonly outlined?: readonly number[]
  /** Wall cells, filled with ink. */
  readonly blocked?: readonly number[]
  readonly marks?: readonly { readonly cell: number; readonly text: string }[]
  readonly paths?: readonly (readonly number[])[]
  readonly pathColour?: string
  /** One action per cell, drawn as an arrow (−1: none). */
  readonly arrows?: ArrayLike<number>
}

/**
 * The figure of a grid chart drawn with {@link gridAxes}: hidden axes keep the figure's axis padding, so the left,
 * right and bottom padding go to the grid (the top keeps room for a colour-bar label).
 */
export function gridFigure(fig: Figure): Figure {
  return { ...fig, padding: { ...fig.padding, left: 4, right: 0, bottom: 4 } }
}

/** The axis options of a grid chart: one unit per cell, no ticks. */
export function gridAxes(width: number, height: number) {
  return {
    aspect: 'equal' as const,
    x: { limits: [-0.5, width - 0.5] as [number, number], show: false, splitLine: false },
    y: { limits: [-0.5, height - 0.5] as [number, number], show: false, splitLine: false },
  }
}

export function gridLayers(t: Tokens, o: GridDraw): Layer[] {
  const { width, height } = o
  const xy = (s: number): [number, number] => [s % width, Math.floor(s / width)]
  const layers: Layer[] = []
  if (o.values) {
    const v = o.values
    const z = Array.from({ length: height }, (_, y) => Array.from({ length: width }, (_, x) => v[y * width + x]))
    layers.push(
      heatmap(z, {
        x: Array.from({ length: width }, (_, i) => i),
        y: Array.from({ length: height }, (_, i) => i),
        smooth: 'cells',
        ...(o.ramp ? { ramp: o.ramp } : {}),
        ...(o.range ? { range: o.range } : {}),
        ...(o.label ? { label: o.label } : {}),
      }),
    )
  }
  const ex: number[] = []
  const ey: number[] = []
  for (let x = 0; x <= width; x++) (ex.push(x - 0.5, x - 0.5, Number.NaN), ey.push(-0.5, height - 0.5, Number.NaN))
  for (let y = 0; y <= height; y++) (ex.push(-0.5, width - 0.5, Number.NaN), ey.push(y - 0.5, y - 0.5, Number.NaN))
  layers.push(lines([{ x: ex, y: ey, colour: t.grid, width: 1 }]))
  if (o.outlined && o.outlined.length > 0)
    layers.push(
      polygons(
        o.outlined.map((s) => {
          const [x, y] = xy(s)
          return {
            name: 'mud',
            points: [
              [x - 0.42, y - 0.42],
              [x + 0.42, y - 0.42],
              [x + 0.42, y + 0.42],
              [x - 0.42, y + 0.42],
            ] as [number, number][],
            colour: t.tab3,
            opacity: 0.15,
            edges: true,
          }
        }),
      ),
    )
  if (o.blocked && o.blocked.length > 0)
    layers.push(
      polygons(
        o.blocked.map((s) => {
          const [x, y] = xy(s)
          return {
            name: 'wall',
            points: [
              [x - 0.5, y - 0.5],
              [x + 0.5, y - 0.5],
              [x + 0.5, y + 0.5],
              [x - 0.5, y + 0.5],
            ] as [number, number][],
            colour: t.fg,
            opacity: 0.7,
            edges: false,
          }
        }),
      ),
    )
  if (o.paths && o.paths.length > 0) {
    const px: number[] = []
    const py: number[] = []
    o.paths.forEach((p, i) => {
      // A fixed small offset per episode, on a 5 x 5 lattice inside the cell.
      const dx = ((i % 5) - 2) * 0.06
      const dy = ((Math.floor(i / 5) % 5) - 2) * 0.06
      for (const s of p) {
        const [x, y] = xy(s)
        px.push(x + dx)
        py.push(y + dy)
      }
      px.push(Number.NaN)
      py.push(Number.NaN)
    })
    layers.push(lines([{ name: 'demonstrations', x: px, y: py, colour: o.pathColour ?? t.fg, width: 1, opacity: 0.5 }]))
  }
  if (o.arrows) {
    const a = o.arrows
    const arrows = Array.from({ length: width * height }, (_, s) => s).flatMap((s) => {
      const k = a[s]
      if (!(k >= 0 && k < 4)) return []
      const [x, y] = xy(s)
      const [dx, dy] = MOVES[k]
      return [
        {
          from: [x - 0.25 * dx, y - 0.25 * dy] as [number, number],
          to: [x + 0.25 * dx, y + 0.25 * dy] as [number, number],
          magnitude: 1,
        },
      ]
    })
    if (arrows.length > 0) layers.push(vectorField(arrows, { colour: t.fg, head: 6, width: 1.2 }))
  }
  if (o.marks && o.marks.length > 0)
    layers.push(
      points([
        {
          x: o.marks.map((m) => xy(m.cell)[0]),
          y: o.marks.map((m) => xy(m.cell)[1]),
          labels: o.marks.map((m) => m.text),
          labelPosition: 'inside',
          labelColour: t.fg,
          labelWeight: 'bold',
          symbol: 'none',
        },
      ]),
    )
  return layers
}

/** The action with the largest probability in each state. */
export const modeActions = (policy: readonly (readonly number[])[]) =>
  policy.map((p) => p.reduce((best, v, a) => (v > (p[best] ?? -1) ? a : best), 0))
