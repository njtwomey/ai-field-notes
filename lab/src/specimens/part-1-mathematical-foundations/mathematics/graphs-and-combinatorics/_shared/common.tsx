import type { ReactNode } from 'react'
import type { Graph } from 'omai-engine/graph'
import { structure, type Paint, type StructureEdge, type StructureNode } from 'omai-engine/scene'
import { StructureView } from 'omai-render/react'

/** A labelled row of chips, e.g. a queue or a stack, with a note on which end is which. */
export function Sequence({ label, items, ends }: { label: string; items: readonly string[]; ends?: string }) {
  return (
    <div className="flex min-h-7 flex-wrap items-center gap-1 text-xs">
      <span className="text-muted-foreground">
        {label}
        {ends && <span className="ml-1 opacity-70">({ends})</span>}
      </span>
      {items.length === 0 && <span className="text-muted-foreground italic">empty</span>}
      {items.map((x, i) => (
        <span key={i} className="rounded border bg-muted px-1.5 py-0.5 font-mono tabular-nums">
          {x}
        </span>
      ))}
    </div>
  )
}

/** One body with a footer (e.g. the frontier) below it. */
export function Framed({ children, footer }: { children: ReactNode; footer?: ReactNode }) {
  return (
    <div className="flex w-full flex-col gap-2">
      <div className="min-w-0">{children}</div>
      {footer && <div className="shrink-0">{footer}</div>}
    </div>
  )
}

/** Panels side by side (stacked on a narrow screen), each with a title and an optional footer. */
export function Columns({ panels }: { panels: readonly { title: string; body: ReactNode; footer?: ReactNode }[] }) {
  return (
    <div className="grid w-full grid-cols-1 gap-4 md:grid-cols-2">
      {panels.map((p) => (
        <div key={p.title} className="flex min-w-0 flex-col gap-2">
          <div className="text-sm font-medium">{p.title}</div>
          {p.body}
          {p.footer && <div className="shrink-0">{p.footer}</div>}
        </div>
      ))}
    </div>
  )
}

/** The step state of a node or edge: idle is faded, active is drawn heavier, done is plain. */
export type ItemState = 'idle' | 'active' | 'done'

/** The palette slot k as a scene paint (scenes resolve theme tokens through the provider, so they follow the theme). */
export const slotPaint = (k: number): Paint =>
  (['tab0', 'tab1', 'tab2', 'tab3', 'tab4', 'tab5', 'tab6', 'tab7'] as const)[k % 8] ?? 'fg'

export type GraphPanelProps = {
  /** An omai-engine graph; node labels come from `graph.labels`. */
  graph: Graph
  /** Node centres in grid units (y down), one per node; omitted, the layered layout places them. */
  positions?: readonly (readonly [number, number])[]
  /** Pixels per grid unit (default 64). */
  scale?: number
  shape?: 'circle' | 'pill'
  /** TeX allowed as `$…$`. */
  nodeLabel?: (v: number) => string | undefined
  nodeState?: (v: number) => ItemState | undefined
  /** A palette slot for the node. */
  nodeTone?: (v: number) => number | undefined
  nodeHighlight?: (v: number) => boolean
  /** Text beside the node (TeX allowed as `$…$`). */
  nodeNote?: (v: number) => string | undefined
  notePosition?: 'above' | 'below' | 'left' | 'right'
  /** Edge labels; with `showWeights`, unlabelled edges show their weight. */
  edgeLabel?: (k: number) => string | undefined
  showWeights?: boolean
  edgeState?: (k: number) => ItemState | undefined
  edgeTone?: (k: number) => number | undefined
  edgeHighlight?: (k: number) => boolean
  edgeDashed?: (k: number) => boolean
  ariaLabel?: string
}

/**
 * An omai-engine graph drawn by omai-render's StructureView with per-node and per-edge state, tone, highlight, labels
 * and notes, for stepping through a graph algorithm. Edges both ways between two nodes are bowed apart and a self-loop
 * is drawn as a small loop above its node (manual layout only).
 */
export function GraphPanel(props: GraphPanelProps) {
  const { graph: g, positions, scale = 64, shape = 'circle' } = props
  const at = (v: number): [number, number] | undefined => {
    const p = positions?.[v]
    return p === undefined ? undefined : [p[0] * scale, p[1] * scale]
  }
  const nodes: StructureNode[] = g.labels.map((label, v) => {
    const state = props.nodeState?.(v)
    const tone = props.nodeTone?.(v)
    const highlight = props.nodeHighlight?.(v) ?? false
    const note = props.nodeNote?.(v)
    const p = at(v)
    return {
      id: `n${v}`,
      label: props.nodeLabel?.(v) ?? label,
      role: 'other',
      ...(p === undefined ? {} : { position: p }),
      ...(note === undefined ? {} : { note: { text: note, position: props.notePosition ?? 'above' } }),
      look: {
        shape,
        fill: tone === undefined ? 'bg' : slotPaint(tone),
        fillOpacity: tone === undefined ? 1 : 0.3,
        stroke: highlight ? 'accent' : tone === undefined ? 'fg' : slotPaint(tone),
        strokeWidth: highlight ? 3 : state === 'active' ? 2.5 : 1.2,
        ...(state === 'idle' ? { opacity: 0.35 } : {}),
      },
    }
  })
  const has = new Set(g.edges.map((e) => `${e.source},${e.target}`))
  const edges: StructureEdge[] = g.edges.map((e, k) => {
    const state = props.edgeState?.(k)
    const tone = props.edgeTone?.(k)
    const highlight = props.edgeHighlight?.(k) ?? false
    const label = props.edgeLabel?.(k) ?? (props.showWeights ? String(e.weight) : undefined)
    const a = at(e.source)
    const b = at(e.target)
    let via: [number, number][] | undefined
    if (a && b && e.source === e.target) {
      via = [
        [a[0] - 16, a[1] - 48],
        [a[0] + 16, a[1] - 48],
      ]
    } else if (a && b && g.directed && has.has(`${e.target},${e.source}`)) {
      // Both directions present: bow this one to its left (seen along its direction).
      const dx = b[0] - a[0]
      const dy = b[1] - a[1]
      const len = Math.hypot(dx, dy) || 1
      const off = 0.14 * len
      via = [[(a[0] + b[0]) / 2 + (dy / len) * off, (a[1] + b[1]) / 2 - (dx / len) * off]]
    }
    return {
      from: `n${e.source}`,
      to: `n${e.target}`,
      directed: g.directed,
      ...(label === undefined ? {} : { label }),
      ...(via === undefined ? {} : { via }),
      look: {
        stroke: highlight ? 'accent' : tone === undefined ? 'fg' : slotPaint(tone),
        strokeWidth: highlight || state === 'active' ? 3 : tone === undefined ? 1.2 : 2,
        ...(props.edgeDashed?.(k) ? { dash: [5, 4] } : {}),
        ...(state === 'idle' ? { opacity: 0.3 } : {}),
      },
    }
  })
  const s = structure(g.directed ? 'digraph' : 'graph', nodes, edges, { direction: 'right' })
  return (
    <div role="img" aria-label={props.ariaLabel ?? 'A graph'} className="w-full">
      <StructureView
        structure={s}
        layout={positions === undefined ? 'layered' : 'manual'}
        frame={false}
        details={false}
        zoomControls={false}
      />
    </div>
  )
}
