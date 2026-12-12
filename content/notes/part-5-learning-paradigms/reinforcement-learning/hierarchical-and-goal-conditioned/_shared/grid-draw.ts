/**
 * Layers that draw a grid layout (`./layout`) on a cartesian chart in cell units: a value per free cell as colour,
 * the walls, arrows for a move per cell, paths, emphasised and faint cell markers, and text marks.
 */
import { heatmap, type Layer, lines, points, polygons, type RampSpec, vectorField } from 'omai-render/charts'
import type { Tokens } from 'omai-render/theme'
import { type GridLayout, MOVE_XY } from './layout'

/** The free cell drawn nearest to a chart point (rounded to the lattice), or -1 on a wall. */
export function cellNear(layout: GridLayout, p: readonly [number, number]): number {
  return layout.cellAt(layout.height - 1 - Math.round(p[1]), Math.round(p[0]))
}

/** A drag constraint that keeps a handle on the centre of a free cell (it stays put over a wall). */
export function onFreeCell(layout: GridLayout, current: number) {
  return (p: readonly [number, number]): [number, number] => {
    const x = Math.min(layout.width - 1, Math.max(0, Math.round(p[0])))
    const y = Math.min(layout.height - 1, Math.max(0, Math.round(p[1])))
    const cell = layout.cellAt(layout.height - 1 - y, x)
    return cell >= 0 ? [x, y] : layout.xy(current)
  }
}

/** The axis options of a grid chart: one unit per cell, no ticks. */
export function gridAxes(layout: GridLayout) {
  return {
    aspect: 'equal' as const,
    x: { limits: [-0.5, layout.width - 0.5] as [number, number], show: false, splitLine: false },
    y: { limits: [-0.5, layout.height - 0.5] as [number, number], show: false, splitLine: false },
  }
}

export type GridPath = { readonly name: string; readonly cells: readonly number[]; readonly colour: string }

export type GridDraw = {
  /** A value per free cell, drawn as colour (walls are left transparent). */
  readonly values?: ArrayLike<number>
  readonly range?: readonly [number, number]
  readonly ramp?: RampSpec
  readonly label?: string
  /** One move per free cell, drawn as an arrow (-1: none). */
  readonly arrows?: ArrayLike<number>
  readonly arrowColour?: string
  /** Paths through cell centres. */
  readonly paths?: readonly GridPath[]
  /** Emphasised cells, drawn as ink diamonds. */
  readonly diamonds?: { readonly name: string; readonly cells: readonly number[] }
  /** Faint markers on cells (candidate subgoals). */
  readonly dots?: { readonly name: string; readonly cells: readonly number[] }
  /** Text marks on cells (S, G). */
  readonly marks?: readonly { readonly cell: number; readonly text: string }[]
}

export function gridLayers(t: Tokens, layout: GridLayout, o: GridDraw): Layer[] {
  const { width, height } = layout
  const layers: Layer[] = []
  if (o.values) {
    const v = o.values
    // heatmap rows run bottom-up: chart row y is layout row height - 1 - y.
    const z = Array.from({ length: height }, (_, y) =>
      Array.from({ length: width }, (_, x) => {
        const cell = layout.cellAt(height - 1 - y, x)
        return cell >= 0 ? (v[cell] ?? Number.NaN) : Number.NaN
      }),
    )
    layers.push(
      heatmap(z, {
        x: Array.from({ length: width }, (_, i) => i),
        y: Array.from({ length: height }, (_, i) => i),
        smooth: 'cells',
        ...(o.ramp ? { ramp: o.ramp } : {}),
        ...(o.range ? { range: [o.range[0], o.range[1]] as [number, number] } : {}),
        ...(o.label ? { label: o.label } : {}),
      }),
    )
  }
  const ex: number[] = []
  const ey: number[] = []
  for (let x = 0; x <= width; x++) (ex.push(x - 0.5, x - 0.5, Number.NaN), ey.push(-0.5, height - 0.5, Number.NaN))
  for (let y = 0; y <= height; y++) (ex.push(-0.5, width - 0.5, Number.NaN), ey.push(y - 0.5, y - 0.5, Number.NaN))
  layers.push(lines([{ x: ex, y: ey, colour: t.grid, width: 1 }]))
  if (layout.walls.length > 0)
    layers.push(
      polygons(
        layout.walls.map(([r, c]) => {
          const x = c
          const y = height - 1 - r
          return {
            name: 'wall',
            points: [
              [x - 0.5, y - 0.5],
              [x + 0.5, y - 0.5],
              [x + 0.5, y + 0.5],
              [x - 0.5, y + 0.5],
            ] as [number, number][],
            colour: t.fg,
            opacity: 0.75,
            edges: false,
          }
        }),
      ),
    )
  if (o.dots && o.dots.cells.length > 0)
    layers.push(
      points([
        {
          name: o.dots.name,
          x: o.dots.cells.map((s) => layout.xy(s)[0]),
          y: o.dots.cells.map((s) => layout.xy(s)[1]),
          colour: t.muted,
          size: 5,
        },
      ]),
    )
  if (o.arrows) {
    const a = o.arrows
    const arrows = layout.cells.flatMap((_, s) => {
      const k = a[s] ?? -1
      const m = MOVE_XY[k]
      if (!m) return []
      const [x, y] = layout.xy(s)
      return [
        {
          from: [x - 0.25 * m[0], y - 0.25 * m[1]] as [number, number],
          to: [x + 0.25 * m[0], y + 0.25 * m[1]] as [number, number],
          magnitude: 1,
        },
      ]
    })
    if (arrows.length > 0) layers.push(vectorField(arrows, { colour: o.arrowColour ?? t.fg, head: 5, width: 1.1 }))
  }
  for (const p of o.paths ?? []) {
    if (p.cells.length === 0) continue
    layers.push(
      lines([
        {
          name: p.name,
          x: p.cells.map((s) => layout.xy(s)[0]),
          y: p.cells.map((s) => layout.xy(s)[1]),
          colour: p.colour,
          width: 2,
        },
      ]),
    )
  }
  if (o.diamonds && o.diamonds.cells.length > 0)
    layers.push(
      points([
        {
          name: o.diamonds.name,
          x: o.diamonds.cells.map((s) => layout.xy(s)[0]),
          y: o.diamonds.cells.map((s) => layout.xy(s)[1]),
          colour: t.fg,
          symbol: 'diamond',
          size: 10,
        },
      ]),
    )
  if (o.marks && o.marks.length > 0)
    layers.push(
      points([
        {
          x: o.marks.map((m) => layout.xy(m.cell)[0]),
          y: o.marks.map((m) => layout.xy(m.cell)[1]),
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
