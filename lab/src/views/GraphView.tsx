import { useMemo } from 'react'
import type { Graph } from 'omai-engine/graph'
import { structure, type Paint, type StructureEdge, type StructureNode } from 'omai-engine/scene'
import { StructureView } from 'omai-render/react'
import { formatValue } from './format'

/** A per-node or per-edge value: an array indexed like the nodes (edges), or a function of the index. */
export type PerItem<T> = readonly (T | undefined)[] | ((i: number) => T | undefined)

const at = <T,>(p: PerItem<T> | undefined, i: number): T | undefined =>
  p === undefined ? undefined : typeof p === 'function' ? p(i) : p[i]

/** The step state of a node or edge: idle is faded, active is drawn heavier, done is plain. */
export type ElementState = 'idle' | 'active' | 'done'

/** A side of a node for a note: north (above), south (below), east (right) or west (left). */
export type Side = 'n' | 's' | 'e' | 'w'

const POSITION = { n: 'above', s: 'below', e: 'right', w: 'left' } as const

/** The palette slot k as a scene paint (scenes resolve theme tokens through the provider, so they follow the theme). */
const slotPaint = (k: number): Paint =>
  (['tab0', 'tab1', 'tab2', 'tab3', 'tab4', 'tab5', 'tab6', 'tab7', 'tab8', 'tab9'] as const)[((k % 10) + 10) % 10] ??
  'fg'

export type GraphViewProps = {
  /** An omai-engine graph (`omai-engine/graph`). Node labels come from `graph.labels`. */
  graph: Graph
  ariaLabel?: string
  /**
   * Where nodes go: `layered` (ranks by depth, for directed graphs), `force` (a seeded force-directed layout),
   * `circle`, or explicit centres in grid units (one per node, y down). Default: layered when directed, force when
   * undirected.
   */
  layout?: 'layered' | 'force' | 'circle' | readonly (readonly [number, number])[]
  /** The layered layout's direction (default right) and spacing in pixels. */
  layered?: { direction?: 'right' | 'down'; rankSep?: number; nodeSep?: number }
  /** Pixels per grid unit of explicit positions (default 64). */
  scale?: number
  /** Step state of each node and edge (`idle` faded, `active` emphasised, `done` plain). */
  nodeState?: PerItem<ElementState>
  edgeState?: PerItem<ElementState>
  /** Palette slot of each node and edge. */
  nodeTone?: PerItem<number>
  edgeTone?: PerItem<number>
  /** Accent-coloured nodes and edges, e.g. the current node. */
  nodeHighlight?: PerItem<boolean>
  edgeHighlight?: PerItem<boolean>
  /** Node labels (TeX in `$…$` allowed), overriding the graph's. */
  nodeLabels?: PerItem<string>
  /** A note beside each node on one side, e.g. `{ n: '$d = 3$' }` (the first side given is drawn). */
  nodeNotes?: PerItem<Partial<Record<Side, string>>>
  /** Edge labels; with `showWeights`, unlabelled edges show their weight. */
  edgeLabels?: PerItem<string>
  showWeights?: boolean
  /** Text riding on each edge after its label, e.g. a flow. */
  edgeNotes?: PerItem<string>
  edgeDashed?: PerItem<boolean>
  /** Further overrides of each node's or edge's structure entry. */
  node?: (v: number) => Partial<StructureNode>
  edge?: (k: number) => Partial<StructureEdge>
  onNodeClick?: (v: number) => void
}

const id = (v: number) => `n${v}`

/**
 * An omai-engine graph drawn by omai-render's `StructureView`: circles for nodes, straight edges (arrows when directed;
 * under explicit positions, edges joining the same pair are bowed apart and a self-loop drawn above its node), with
 * optional per-node and per-edge state, tone, labels and notes for stepping through an algorithm.
 */
export function GraphView({
  graph,
  ariaLabel = 'A graph',
  layout,
  layered,
  scale = 64,
  nodeState,
  edgeState,
  nodeTone,
  edgeTone,
  nodeHighlight,
  edgeHighlight,
  nodeLabels,
  nodeNotes,
  edgeLabels,
  showWeights,
  edgeNotes,
  edgeDashed,
  node,
  edge,
  onNodeClick,
}: GraphViewProps) {
  const directed = graph.directed
  const kind = layout ?? (directed ? 'layered' : 'force')
  const positions = typeof kind === 'string' ? null : kind

  const s = useMemo(() => {
    const pos = (v: number): [number, number] | undefined => {
      const p = positions?.[v]
      return p === undefined ? undefined : [p[0] * scale, p[1] * scale]
    }
    const nodes = graph.labels.map((label, v): StructureNode => {
      const state = at(nodeState, v)
      const tone = at(nodeTone, v)
      const highlight = at(nodeHighlight, v) ?? false
      const notes = at(nodeNotes, v)
      const side = notes ? (Object.keys(notes) as Side[]).find((k) => notes[k] !== undefined) : undefined
      const p = pos(v)
      return {
        id: id(v),
        label: at(nodeLabels, v) ?? label,
        role: 'other',
        ...(p === undefined ? {} : { position: p }),
        ...(side && notes?.[side] !== undefined ? { note: { text: notes[side] ?? '', position: POSITION[side] } } : {}),
        look: {
          shape: 'circle',
          fill: tone === undefined ? 'bg' : slotPaint(tone),
          fillOpacity: tone === undefined ? 1 : 0.3,
          stroke: highlight ? 'accent' : tone === undefined ? 'fg' : slotPaint(tone),
          strokeWidth: highlight ? 3 : state === 'active' ? 2.5 : 1.2,
          ...(state === 'idle' ? { opacity: 0.35 } : {}),
        },
        ...node?.(v),
      }
    })
    // Edges joining the same pair of nodes (either way round), to bow them apart under explicit positions.
    const pairs = new Map<string, number[]>()
    graph.edges.forEach((e, k) => {
      const key = e.source < e.target ? `${e.source},${e.target}` : `${e.target},${e.source}`
      pairs.set(key, [...(pairs.get(key) ?? []), k])
    })
    const edges = graph.edges.map((e, k): StructureEdge => {
      const state = at(edgeState, k)
      const tone = at(edgeTone, k)
      const highlight = at(edgeHighlight, k) ?? false
      const text = [at(edgeLabels, k) ?? (showWeights ? formatValue(e.weight) : undefined), at(edgeNotes, k)]
        .filter((x): x is string => x !== undefined)
        .join(' ')
      const a = pos(e.source)
      const b = pos(e.target)
      let via: [number, number][] | undefined
      if (a && b && e.source === e.target) {
        via = [
          [a[0] - 16, a[1] - 48],
          [a[0] + 16, a[1] - 48],
        ]
      } else if (a && b) {
        const key = e.source < e.target ? `${e.source},${e.target}` : `${e.target},${e.source}`
        const group = pairs.get(key) ?? [k]
        if (group.length > 1) {
          // Spread the pair's edges either side of the straight line, flipped for edges running the other way.
          const bend = (group.indexOf(k) - (group.length - 1) / 2) * (e.source < e.target ? 1 : -1)
          const dx = b[0] - a[0]
          const dy = b[1] - a[1]
          const len = Math.hypot(dx, dy) || 1
          const off = 0.18 * len * bend
          via = [[(a[0] + b[0]) / 2 + (dy / len) * off, (a[1] + b[1]) / 2 - (dx / len) * off]]
        }
      }
      return {
        from: id(e.source),
        to: id(e.target),
        directed,
        ...(text ? { label: text } : {}),
        ...(via === undefined ? {} : { via }),
        look: {
          stroke: highlight ? 'accent' : tone === undefined ? 'fg' : slotPaint(tone),
          strokeWidth: highlight || state === 'active' ? 3 : tone === undefined ? 1.2 : 2,
          ...(at(edgeDashed, k) ? { dash: [5, 4] } : {}),
          ...(state === 'idle' ? { opacity: 0.3 } : {}),
        },
        ...edge?.(k),
      }
    })
    return structure(directed ? 'digraph' : 'graph', nodes, edges, { direction: layered?.direction ?? 'right' })
  }, [
    graph,
    positions,
    scale,
    directed,
    layered,
    nodeState,
    edgeState,
    nodeTone,
    edgeTone,
    nodeHighlight,
    edgeHighlight,
    nodeLabels,
    nodeNotes,
    edgeLabels,
    showWeights,
    edgeNotes,
    edgeDashed,
    node,
    edge,
  ])

  return (
    <div role="img" aria-label={ariaLabel} className="w-full">
      <StructureView
        structure={s}
        layout={positions ? 'manual' : kind === 'circle' ? 'circular' : kind === 'force' ? 'force' : 'layered'}
        {...(layered?.rankSep === undefined ? {} : { rankSep: layered.rankSep })}
        {...(layered?.nodeSep === undefined ? {} : { nodeSep: layered.nodeSep })}
        frame={false}
        details={false}
        zoomControls={false}
        {...(onNodeClick ? { onNodeClick: (n: StructureNode) => onNodeClick(Number(n.id.slice(1))) } : {})}
      />
    </div>
  )
}
