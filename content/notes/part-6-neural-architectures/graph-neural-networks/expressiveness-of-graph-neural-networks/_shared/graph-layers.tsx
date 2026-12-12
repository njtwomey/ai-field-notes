/**
 * Layers that draw a small graph in a bare chart: edges as one broken line, nodes as points grouped by class (a colour
 * class of colour refinement, an encoding class), so equal classes share a colour and a marker in every panel.
 */
import { cartesian, type Layer, lines, MARKERS, points, type PointSet } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import type { Tokens } from 'omai-render/theme'
import type { Drawn } from './graph-pairs'

export type GraphLayerOptions = {
  /** A class per node; class k takes palette slot k in every panel. Absent: all nodes muted. */
  classes?: ArrayLike<number>
  /** Legend names of the classes. */
  classNames?: readonly string[]
  /** Text beside each node. */
  labels?: readonly string[]
  /** Edges (as indices into `d.edges`) drawn dashed and muted, e.g. a deleted edge. */
  removedEdges?: ReadonlySet<number>
  /** Nodes ringed in ink, e.g. a deleted node or an ego root. */
  marked?: readonly number[]
}

/** An axis range. */
export type Range = [number, number]

/** The palette colour of slot k (the eight categorical slots of design/palette.json, cycled past the eighth). */
export function slotColour(t: Tokens, k: number): string {
  const slots = [t.tab0, t.tab1, t.tab2, t.tab3, t.tab4, t.tab5, t.tab6, t.tab7]
  return slots[((k % slots.length) + slots.length) % slots.length] ?? t.fg
}

/** The axis range of a drawing, padded by `pad` on every side. */
export function drawingRange(ds: readonly Drawn[], pad = 0.45): { x: Range; y: Range } {
  const xs = ds.flatMap((d) => d.pos.map((p) => p[0]))
  const ys = ds.flatMap((d) => d.pos.map((p) => p[1]))
  return {
    x: [Math.min(...xs) - pad, Math.max(...xs) + pad],
    y: [Math.min(...ys) - pad, Math.max(...ys) + pad],
  }
}

/** Edges as one curve, each segment followed by a break. */
function segments(d: Drawn, es: readonly (readonly [number, number])[]): { x: number[]; y: number[] } {
  return {
    x: es.flatMap(([a, b]) => [d.pos[a][0], d.pos[b][0], NaN]),
    y: es.flatMap(([a, b]) => [d.pos[a][1], d.pos[b][1], NaN]),
  }
}

/** The layers of one graph drawing, edges first. */
export function graphLayers(d: Drawn, t: Tokens, options: GraphLayerOptions = {}): Layer[] {
  const kept = d.edges.filter((_, k) => !options.removedEdges?.has(k))
  const removed = d.edges.filter((_, k) => options.removedEdges?.has(k) === true)
  const layers: Layer[] = [lines([{ name: 'edges', ...segments(d, kept), colour: t.fgSecondary, width: 1.5 }])]
  if (removed.length > 0) {
    layers.push(lines([{ name: 'removed edge', ...segments(d, removed), colour: t.muted, width: 1.5, dash: 'dashed' }]))
  }
  const sets: PointSet[] = []
  // A marked node is an ink disc drawn under its class marker, which shows as a ring around it.
  const marked = options.marked ?? []
  if (marked.length > 0) {
    sets.push({
      name: 'marked node',
      x: marked.map((v) => d.pos[v][0]),
      y: marked.map((v) => d.pos[v][1]),
      colour: t.fg,
      size: 24,
    })
  }
  const labelled = (nodes: number[]) => (options.labels ? { labels: nodes.map((v) => options.labels?.[v] ?? '') } : {})
  const classes = options.classes
  if (classes) {
    const ids = [...new Set(Array.from(classes))].sort((a, b) => a - b)
    for (const c of ids) {
      const nodes = d.pos.map((_, v) => v).filter((v) => classes[v] === c)
      sets.push({
        name: options.classNames?.[c] ?? `class ${c + 1}`,
        x: nodes.map((v) => d.pos[v][0]),
        y: nodes.map((v) => d.pos[v][1]),
        colour: slotColour(t, c),
        symbol: MARKERS[c % MARKERS.length],
        size: 14,
        ...labelled(nodes),
      })
    }
  } else {
    const nodes = d.pos.map((_, v) => v)
    sets.push({
      name: 'nodes',
      x: nodes.map((v) => d.pos[v][0]),
      y: nodes.map((v) => d.pos[v][1]),
      colour: t.muted,
      size: 14,
      ...labelled(nodes),
    })
  }
  layers.push(points(sets.filter((s) => d.pos.length > 0 && (s.x as number[]).length > 0)))
  return layers
}

/** A bare chart of graph layers with equal axis units, a title and no legend. */
export function graphChart(fig: Figure, layers: readonly Layer[], range: { x: Range; y: Range }, title?: string) {
  return cartesian(layers, {
    figure: fig,
    ...(title === undefined ? {} : { title }),
    aspect: 'equal',
    legend: false,
    x: { show: false, splitLine: false, limits: range.x },
    y: { show: false, splitLine: false, limits: range.y },
  })
}
