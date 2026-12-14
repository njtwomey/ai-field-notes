import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, ResponsiveChart, useParams, useTokens, Choice } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Diagram } from '@/components/diagram/Diagram'
import type { DiagramEdge, DiagramNode, DiagramSpec } from '@/components/diagram/types'
import {
  attributionGraph,
  CAPITALS,
  CITIES,
  type GraphNode,
  type Intervention,
  pruneGraph,
  STATE_OF,
  STATES,
} from '../_shared/attribution'

const CITY_OPTIONS = CITIES.map((name, i) => ({ value: String(i), label: name }))
const INTERVENTIONS: { value: Intervention; label: string }[] = [
  { value: 'none', label: 'none' },
  { value: 'inhibit', label: 'inhibit the state feature ($\\times -1$)' },
  { value: 'swap', label: 'swap in the next state' },
]
const GRID = Array.from({ length: 61 }, (_, i) => i / 100)
const fmt = (v: number) => formatNumber(v, { digits: 2 })
/** Transcoder features in a graph. */
const features = (p: { nodes: GraphNode[] }) => p.nodes.filter((n) => n.layer === 1 || n.layer === 2).length

/** Column and row of a node in the diagram: one column per layer, one fixed row per feature. */
function place(n: GraphNode): { x: number; y: number } {
  const x = n.layer * 4.2
  if (n.layer === 0) return { x, y: 1.8 }
  const index = Number(n.id.split('-').at(-1))
  const row = Number.isNaN(index) ? 3 : index
  return { x, y: row * 1.2 }
}

/**
 * The attribution graph of a hand-built two-hop replacement model (city → state → capital) on one prompt, pruned by a
 * threshold on each edge's share of its target's input, with interventions on the state feature.
 */
export function CircuitGraph() {
  const t = useTokens()
  const { values, set } = useParams({ city: '0', intervention: 'none' as Intervention, threshold: 0.2 })
  const { city, intervention, threshold } = values
  const cityIndex = Number(city)

  const graph = useMemo(() => attributionGraph(cityIndex, intervention), [cityIndex, intervention])
  const pruned = useMemo(() => pruneGraph(graph, threshold), [graph, threshold])
  const sweep = useMemo(() => GRID.map((g) => pruneGraph(graph, g)), [graph])

  const spec: DiagramSpec = useMemo(() => {
    const top = Math.max(...graph.probabilities)
    const nodes: DiagramNode[] = pruned.nodes.map((n) => {
      const { x, y } = place(n)
      const capital = n.layer === 3 ? Number(n.id.split('-')[1]) : -1
      const p = capital >= 0 ? (graph.probabilities[capital] ?? 0) : 0
      return {
        id: n.id,
        x,
        y,
        shape: 'box' as const,
        w: 2.9,
        h: 0.9,
        small: true,
        tone: n.layer === 0 ? ('ink' as const) : n.layer === 1 ? 1 : n.layer === 2 ? 2 : 0,
        dashed: n.clamped,
        label:
          n.layer === 0
            ? `token: ${n.label}`
            : n.layer === 3
              ? `${n.label}  $p$ = ${fmt(p)}`
              : `${n.label}  $a$ = ${fmt(n.value)}${n.clamped ? ' (set)' : ''}`,
        ...(n.layer === 3 ? { shade: p, highlight: p === top } : {}),
      }
    })
    const edges: DiagramEdge[] = pruned.edges.map((e) => ({
      from: e.from,
      to: e.to,
      route: 'straight' as const,
      tone: e.weight >= 0 ? 0 : 7,
      highlight: e.share >= 0.5,
      label: fmt(e.weight),
      labelPos: 0.3,
    }))
    return { unit: 40, nodes, edges }
  }, [pruned, graph])

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'edges kept', x: GRID, y: sweep.map((p) => p.edges.length), colour: t.tab0, width: 2 },
            { name: 'features kept', x: GRID, y: sweep.map(features), colour: t.tab1, width: 2 },
          ]),
        ],
        {
          figure: fig,
          x: { label: "threshold on an edge's share of its target's input", limits: [0, 0.6] },
          y: { label: 'count', limits: [0, Math.max(4, (sweep[0]?.edges.length ?? 0) + 2)] },
        },
      ),
    [sweep, t],
  )

  const state = STATE_OF[cityIndex] ?? 0
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="An attribution graph and its pruning"
      caption={`A two-layer replacement model built by hand reads one city and outputs the capital of its state. Its 24-dimensional residual stream holds 12 overlapping random directions, one per city, state and capital. Transcoder 1 (orange) has a feature per state that reads the state's two cities and writes the state's direction, and a Dallas feature that writes a little of Austin's direction directly. Transcoder 2 (green) has a "say capital" feature per state that reads the state and writes its capital while pushing the other capitals down. Each box is an active feature with its activation $a$, or an output with its probability. Each arrow is a direct linear effect $a_s (d_s \\cdot e_t)$: blue raises the target, red lowers it, heavy arrows carry at least half of the target's input. An edge is kept when its share of the target's total absolute input reaches the threshold; drag the line on the chart to move it, and features left with no input or no output are dropped. Small edges and weakly active features come from the overlap of the directions and disappear first; the two-hop path city → state → say capital survives longest. For Dallas the shortcut feature adds a second, direct path to Austin. The interventions set the state feature to minus its activation, or move its activation to the next state's feature, and recompute the rest: for Houston the swap turns Austin into Sacramento, for Dallas the shortcut keeps Austin competitive.`}
      controls={
        <>
          <Choice label="city" value={city} options={CITY_OPTIONS} onChange={(v) => set({ city: v })} width="auto" />
          <Choice
            label="intervention"
            value={intervention}
            options={INTERVENTIONS}
            onChange={(v) => set({ intervention: v })}
            width="auto"
          />
        </>
      }
      readouts={[
        { label: 'threshold', value: fmt(threshold) },
        ...CAPITALS.map((name, k) => ({ label: `$p$(${name})`, value: fmt(graph.probabilities[k] ?? 0) })),
        { label: 'state feature', value: STATES[state] ?? '' },
        {
          label: 'features, edges kept',
          value: `${features(pruned)} of ${features(graph)}, ${pruned.edges.length} of ${graph.edges.filter((e) => e.weight !== 0).length}`,
        },
      ]}
    >
      <Diagram
        spec={spec}
        ariaLabel="Attribution graph: token, transcoder features and output logits joined by weighted edges"
      />
      <ResponsiveChart
        className="mt-4 min-w-0"
        aspect={720 / 200}
        build={build}
        overlay={
          <DraggableLine
            colour={t.tab2}
            axis="x"
            value={threshold}
            onChange={(x) => set({ threshold: Math.round(Math.max(0, Math.min(0.6, x)) * 100) / 100 })}
            min={0}
            max={0.6}
            step={0.01}
            label="threshold"
          />
        }
      />
    </FigureFrame>
  )
}
