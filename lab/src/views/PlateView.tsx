import { useMemo } from 'react'
import type { Structure } from 'omai-engine/scene'
import { StructureView } from 'omai-render/react'

export type PlateViewProps = {
  /**
   * A graphical model as a structure: omai-engine `toStructure` of a model (`omai-engine/probprog/model`), of a
   * program (`omai-engine/probprog`) or of a `pgm` model (plate models give `plate` groups).
   */
  graph: Structure
  /** Fixed centres (grid units, y down) by node id, overriding the automatic layout when every node has one. */
  positions?: Readonly<Record<string, readonly [number, number]>>
  /** Pixels per grid unit of `positions` (default 72). */
  scale?: number
  /** Node ids drawn in the accent colour, e.g. the node a figure is about. */
  highlight?: readonly string[]
  /** Called with a node's id when it is clicked. */
  onNodeClick?: (name: string) => void
  ariaLabel?: string
}

/**
 * A graphical model in plate notation, drawn by omai-render's `StructureView` (which prepares a model's structure with
 * `modelGraph`): latent variables as circles, observed ones shaded, deterministic ones as double circles, parameters
 * small, factors as squares; plates as frames labelled with their size, crossing plates overlapping.
 */
export function PlateView({ graph, positions, scale = 72, highlight, onNodeClick, ariaLabel }: PlateViewProps) {
  const s = useMemo((): Structure => {
    if (!positions && !highlight?.length) return graph
    const on = new Set(highlight ?? [])
    return {
      ...graph,
      nodes: graph.nodes.map((n) => {
        const p = positions?.[n.id]
        return {
          ...n,
          ...(p ? { position: [p[0] * scale, p[1] * scale] as const } : {}),
          ...(on.has(n.id) ? { look: { ...n.look, stroke: 'accent' as const, strokeWidth: 2.5 } } : {}),
        }
      }),
    }
  }, [graph, positions, scale, highlight])
  const manual = positions !== undefined && graph.nodes.every((n) => positions[n.id] !== undefined)
  return (
    <div
      role="img"
      aria-label={ariaLabel ?? `${graph.title ?? 'A graphical model'} in plate notation`}
      className="w-full"
    >
      <StructureView
        structure={s}
        {...(manual ? { layout: 'manual' as const } : {})}
        frame={false}
        zoomControls={false}
        {...(onNodeClick ? { onNodeClick: (n: { id: string }) => onNodeClick(n.id) } : {})}
      />
    </div>
  )
}
