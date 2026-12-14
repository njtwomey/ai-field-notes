import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { forceLayout } from 'omai-render/layout'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { augmentView, BLOCK, P_IN, P_OUT, smoothingByDepth, twoCommunityGraph } from '../_shared/augmentation'

const DEPTH = 24
const DRAWS = 8

/** Edges between positioned nodes as one curve, each edge followed by a break. */
const edgeCurve = (pos: readonly { x: number; y: number }[], edges: readonly (readonly [number, number])[]) => ({
  x: edges.flatMap(([a, b]) => [pos[a].x, pos[b].x, Number.NaN]),
  y: edges.flatMap(([a, b]) => [pos[a].y, pos[b].y, Number.NaN]),
})

/**
 * One augmented view of a two-community graph (DropEdge, random edge addition, node feature masking) drawn over the
 * original, and the relative Dirichlet energy of features propagated through weightless GCN layers on the full graph
 * against a fresh DropEdge draw per layer.
 */
export function AugmentedViews() {
  const t = useTokens()
  const { values, set } = useParams({ pEdge: 0.3, pAdd: 0, pMask: 0.3, draw: 1 })
  const { pEdge, pAdd, pMask, draw } = values

  const g = useMemo(() => twoCommunityGraph(1), [])
  const layout = useMemo(() => {
    const l = forceLayout(
      {
        nodes: g.labels.map((_, i) => ({ id: String(i), width: 1, height: 1 })),
        edges: g.edges.map(([a, b]) => ({ from: String(a), to: String(b) })),
      },
      { seed: 1 },
    )
    return g.labels.map((_, i) => l.nodes[String(i)] ?? { x: 0, y: 0 })
  }, [g])
  const view = useMemo(() => augmentView(g, pEdge, pAdd, pMask, draw), [g, pEdge, pAdd, pMask, draw])
  const smoothing = useMemo(() => smoothingByDepth(g, pEdge, DEPTH, DRAWS, 1), [g, pEdge])

  const buildView = useCallback(
    (fig: Figure) => {
      const kept = g.edges.filter((_, i) => view.kept[i])
      const dropped = g.edges.filter((_, i) => !view.kept[i])
      const at = (rows: readonly number[]) => ({ x: rows.map((i) => layout[i].x), y: rows.map((i) => layout[i].y) })
      const nodes = (c: number, masked: boolean) =>
        g.labels.flatMap((l, i) => (l === c && view.masked[i] === masked ? [i] : []))
      const edgeSets = [
        { name: 'dropped edge', edges: dropped, colour: t.muted, width: 0.8, dash: 'dashed' as const, opacity: 0.5 },
        { name: 'kept edge', edges: kept, colour: t.fg, width: 0.8, opacity: 0.45 },
        { name: 'added edge', edges: view.added, colour: t.tab7, width: 1, opacity: 0.8 },
      ].filter((s) => s.edges.length > 0)
      const nodeSets = [
        { name: 'no unmasked neighbour', ...at(view.stranded), colour: t.fg, symbol: 'diamond', size: 16 },
        { name: 'community 1', ...at(nodes(0, false)), colour: t.tab0, size: 9 },
        { name: 'community 2', ...at(nodes(1, false)), colour: t.tab1, symbol: 'rect', size: 8 },
        { name: 'masked, community 1', ...at(nodes(0, true)), colour: t.muted, size: 9 },
        { name: 'masked, community 2', ...at(nodes(1, true)), colour: t.muted, symbol: 'rect', size: 8 },
      ].filter((s) => s.x.length > 0)
      return cartesian(
        [
          ...(edgeSets.length > 0
            ? [
                lines(
                  edgeSets.map(({ edges, ...rest }) => ({
                    ...rest,
                    ...edgeCurve(layout, edges),
                  })),
                ),
              ]
            : []),
          ...(nodeSets.length > 0 ? [points(nodeSets)] : []),
        ],
        {
          figure: fig,
          title: 'one augmented view',
          aspect: 'equal',
          x: { show: false, splitLine: false },
          y: { show: false, splitLine: false },
        },
      )
    },
    [g, layout, view, t],
  )

  const buildSmoothing = useCallback(
    (fig: Figure) => {
      const depth = smoothing.full.map((_, l) => l)
      return cartesian(
        [
          lines([
            { name: 'full graph', x: depth, y: smoothing.full, colour: t.tab2, width: 2 },
            {
              name: `DropEdge, $p_e = ${formatNumber(pEdge)}$`,
              x: depth,
              y: smoothing.dropEdge,
              colour: t.tab4,
              width: 2,
            },
          ]),
        ],
        {
          figure: fig,
          title: 'smoothing over GCN layers',
          x: { label: 'layers $L$', limits: [0, DEPTH] },
          y: { label: 'Dirichlet energy / squared norm', scale: 'log', limits: [1e-6, 1] },
        },
      )
    },
    [smoothing, pEdge, t],
  )

  const total = g.edges.length
  const fmt = (v: number) => (Number.isFinite(v) ? formatNumber(v, { digits: 3 }) : '—')
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Augmenting a two-community graph"
      caption={`A contextual stochastic block model with ${2 * BLOCK} nodes in two communities (edge probability ${P_IN} inside a community, ${P_OUT} across; ${total} edges, edge homophily 0.83) and 8 Gaussian node features. Left: one augmented view over the original layout. DropEdge removes each edge with probability $p_e$ (dashed grey), random edge addition joins $p_{\\mathrm{add}} |E|$ new node pairs drawn uniformly (red), and feature masking hides each node's features with probability $p_x$ (grey nodes). An ink diamond marks a masked node with no unmasked neighbour left, whose features one round of message passing cannot refill. Change the draw for a new view. At the defaults the view keeps 99 of 140 edges, its homophily stays at 0.84 and 2 of the 17 masked nodes are stranded; adding half as many random edges again drops the homophily to 0.66, since only about 40% of the absent pairs join a community to itself. Right: the Dirichlet energy of the node features over their squared norm after $L$ weightless GCN layers, measured on the full graph. On the full graph it falls geometrically, to 6.2e-3 at 8 layers and 2.8e-6 at 24. With a fresh DropEdge draw at every layer ($p_e = 0.3$, geometric mean of 8 runs) it falls more slowly and levels off near 8e-3: each sampled graph has its own degrees, so the smooth signal it converges towards never matches the full graph's.`}
      controls={
        <>
          <NumberField
            label="edge drop rate $p_e$"
            value={pEdge}
            onChange={(v) => set({ pEdge: v })}
            min={0}
            max={0.95}
            step={0.05}
          />
          <NumberField
            label="edges added $p_{\mathrm{add}}$ (share of $|E|$)"
            value={pAdd}
            onChange={(v) => set({ pAdd: v })}
            min={0}
            max={2}
            step={0.1}
          />
          <NumberField
            label="feature mask rate $p_x$"
            value={pMask}
            onChange={(v) => set({ pMask: v })}
            min={0}
            max={0.95}
            step={0.05}
          />
          <NumberField label="draw" value={draw} onChange={(v) => set({ draw: v })} min={1} max={999} integer />
        </>
      }
      readouts={[
        { label: 'edges in view', value: `${view.edgeCount} (${view.kept.filter(Boolean).length} of ${total} kept)` },
        { label: 'edge homophily of view', value: fmt(view.homophily) },
        { label: 'connected components', value: String(view.components) },
        { label: 'isolated nodes', value: String(view.isolated) },
        { label: 'masked nodes', value: String(view.masked.filter(Boolean).length) },
        { label: 'masked with no unmasked neighbour', value: String(view.stranded.length) },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" square build={buildView} />
        <ResponsiveChart className="min-w-0" aspect={1.1} build={buildSmoothing} />
      </div>
    </FigureFrame>
  )
}
