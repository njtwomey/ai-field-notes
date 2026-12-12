/**
 * Drawing helpers shared by the graph-network figures: edges as one broken line, nodes coloured one by one (a value on
 * the site's diverging or sequential ramp), labelled arrows, a bare chart with equal units, and matrices drawn with
 * row 0 at the top.
 */
import palette from '@design/palette.json'
import { cartesian, heatmap, type Layer, lines, points, type PointSet, vectorField } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { type ColourMode, interpolateColours, type Tokens } from 'omai-render/theme'

/** A position in the plane. */
export type Point = readonly [number, number]
/** An axis range. */
export type Range = [number, number]
/** A segment from one point to another. */
export type Segment = { readonly from: Point; readonly to: Point }

const clamp01 = (t: number) => Math.max(0, Math.min(1, t))

/** Edges between positioned nodes as one curve, each edge followed by a break. */
export function edgeCurve(
  pos: readonly Point[],
  edges: readonly (readonly [number, number])[],
): { x: number[]; y: number[] } {
  return {
    x: edges.flatMap(([a, b]) => [pos[a][0], pos[b][0], Number.NaN]),
    y: edges.flatMap(([a, b]) => [pos[a][1], pos[b][1], Number.NaN]),
  }
}

/** Segments as one curve, each segment followed by a break. */
export function segmentsCurve(segments: readonly Segment[]): { x: number[]; y: number[] } {
  return {
    x: segments.flatMap((s) => [s.from[0], s.to[0], Number.NaN]),
    y: segments.flatMap((s) => [s.from[1], s.to[1], Number.NaN]),
  }
}

/** The site's diverging ramp in a colour mode: the negative stops, the midpoint, the positive stops. */
export function divergingRamp(mode: ColourMode): string[] {
  return [...palette.diverging.negative, palette.diverging.midpoint[mode], ...palette.diverging.positive]
}

/** The colour at fraction t (clamped to [0, 1]) of the site's diverging ramp; 0.5 is the midpoint. */
export function divergingColour(mode: ColourMode, t: number): string {
  return interpolateColours(divergingRamp(mode), clamp01(t))
}

/** The colour at fraction t (clamped to [0, 1]) of the site's sequential ramp. */
export function sequentialColour(t: number): string {
  return interpolateColours(palette.sequential, clamp01(t))
}

/** The site's sequential ramp. */
export const SEQUENTIAL: readonly string[] = palette.sequential

/** Options of {@link colouredNodes}. */
export type ColouredNodeOptions = {
  /** The legend name all the nodes share. */
  name: string
  size?: number
  symbol?: string | readonly string[]
  labels?: readonly string[]
  labelColour?: string
  labelPosition?: PointSet['labelPosition']
}

/**
 * One point set per node, each in its own colour, all under one name (so the legend lists them once and toggles them
 * together): the way to colour nodes by a value with the site's ramps.
 */
export function colouredNodes(pos: readonly Point[], colours: readonly string[], o: ColouredNodeOptions): PointSet[] {
  return pos.map((p, i) => ({
    name: o.name,
    x: [p[0]],
    y: [p[1]],
    colour: colours[i],
    size: o.size ?? 14,
    ...(o.symbol === undefined ? {} : { symbol: typeof o.symbol === 'string' ? o.symbol : o.symbol[i] }),
    ...(o.labels === undefined ? {} : { labels: [o.labels[i] ?? ''] }),
    ...(o.labelColour === undefined ? {} : { labelColour: o.labelColour }),
    ...(o.labelPosition === undefined ? {} : { labelPosition: o.labelPosition }),
  }))
}

/** An arrow, with an optional label at its middle. */
export type Arrow = {
  from: Point
  to: Point
  colour: string
  width?: number
  label?: string
  /** Where the label sits (default the middle). */
  labelAt?: 'middle' | 'end'
}

/** Arrows, one layer each (vectorField takes one width and colour per layer), then their labels. */
export function arrowLayers(arrows: readonly Arrow[], labelColour: string): Layer[] {
  const layers: Layer[] = arrows.map((a) =>
    vectorField([{ from: [a.from[0], a.from[1]], to: [a.to[0], a.to[1]], magnitude: 1 }], {
      colour: a.colour,
      width: a.width ?? 2,
      head: 9,
    }),
  )
  const labelled = arrows.filter((a) => a.label !== undefined)
  if (labelled.length > 0)
    layers.push(
      points([
        {
          x: labelled.map((a) => (a.labelAt === 'end' ? a.to[0] : (a.from[0] + a.to[0]) / 2)),
          y: labelled.map((a) => (a.labelAt === 'end' ? a.to[1] : (a.from[1] + a.to[1]) / 2)),
          labels: labelled.map((a) => a.label ?? ''),
          labelColour,
          labelPosition: 'top',
          symbol: 'none',
        },
      ]),
    )
  return layers
}

/** The axis ranges that fit a set of positions, padded on every side. */
export function positionsRange(pos: readonly Point[], pad = 0.4): { x: Range; y: Range } {
  const xs = pos.map((p) => p[0])
  const ys = pos.map((p) => p[1])
  return {
    x: [Math.min(...xs) - pad, Math.max(...xs) + pad],
    y: [Math.min(...ys) - pad, Math.max(...ys) + pad],
  }
}

/** A chart of a drawing: equal units, hidden axes, a title, and a legend only when asked for. */
export function bareChart(
  fig: Figure,
  layers: readonly Layer[],
  range: { x: Range; y: Range },
  options: { title?: string; legend?: boolean } = {},
) {
  return cartesian(layers, {
    figure: fig,
    ...(options.title === undefined ? {} : { title: options.title }),
    aspect: 'equal',
    legend: options.legend ?? false,
    x: { show: false, splitLine: false, limits: range.x },
    y: { show: false, splitLine: false, limits: range.y },
  })
}

/** Options of {@link matrixLayer}. */
export type MatrixOptions = {
  ramp: readonly string[]
  range: Range
  label?: string
  colourBar?: boolean
  name?: string
  /** Hover text of a cell, by its row and column in the matrix (row 0 the first row). */
  cellText?: (value: number, row: number, col: number) => string
}

/**
 * A matrix as cells with its first row at the top (an inverted row axis): the rows are drawn reversed, so row i
 * sits at y = rows − 1 − i; pair it with {@link matrixAxis} for the row labels. Columns sit at x = 0, 1, ….
 */
export function matrixLayer(z: readonly (readonly number[])[], o: MatrixOptions): Layer {
  const rows = z.length
  const cols = z[0]?.length ?? 0
  return heatmap(
    [...z].reverse().map((r) => [...r]),
    {
      x: Array.from({ length: cols }, (_, j) => j),
      y: Array.from({ length: rows }, (_, i) => i),
      smooth: 'cells',
      ramp: o.ramp,
      range: o.range,
      colourBar: o.colourBar ?? false,
      ...(o.label === undefined ? {} : { label: o.label }),
      ...(o.name === undefined ? {} : { name: o.name }),
      ...(o.cellText === undefined
        ? {}
        : { cellText: (v: number, row: number, col: number) => o.cellText?.(v, rows - 1 - row, col) ?? '' }),
    },
  )
}

/** The row axis of {@link matrixLayer}: integer ticks labelled from the top, row i as `first + i`. */
export function matrixAxis(rows: number, label: string, first = 0) {
  return {
    label,
    limits: [-0.5, rows - 0.5] as Range,
    ticks: { interval: 1 },
    format: (v: number) => (Number.isInteger(v) && v >= 0 && v < rows ? String(first + rows - 1 - v) : ''),
  }
}

/** The column axis of {@link matrixLayer}: integer ticks, column j as `first + j`. */
export function columnAxis(cols: number, label: string, first = 0) {
  return {
    label,
    limits: [-0.5, cols - 0.5] as Range,
    ticks: { interval: 1 },
    format: (v: number) => (Number.isInteger(v) && v >= 0 && v < cols ? String(first + v) : ''),
  }
}

/** The grid lines between the cells of a rows × cols matrix drawn by {@link matrixLayer}, as one broken curve. */
export function cellEdges(rows: number, cols: number): { x: number[]; y: number[] } {
  const xs: number[] = []
  const ys: number[] = []
  for (let j = 0; j <= cols; j++) (xs.push(j - 0.5, j - 0.5, Number.NaN), ys.push(-0.5, rows - 0.5, Number.NaN))
  for (let i = 0; i <= rows; i++) (xs.push(-0.5, cols - 0.5, Number.NaN), ys.push(i - 0.5, i - 0.5, Number.NaN))
  return { x: xs, y: ys }
}

/** The site palette's categorical slot k (ink past the last slot). */
export const slotColour = (t: Tokens, k: number): string =>
  [t.tab0, t.tab1, t.tab2, t.tab3, t.tab4, t.tab5, t.tab6, t.tab7][k] ?? t.fg

/** Ink edges in a chart: a muted thin edge line . */
export function edgeLines(curve: { x: number[]; y: number[] }, colour: string, width = 1.5, name = 'edges'): Layer {
  return lines([{ name, ...curve, colour, width }])
}
