import { useCallback, useMemo } from 'react'
import { lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  useParams,
  usePlayback,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { graph, propagate } from 'omai-engine/graph'
import { aggregate } from 'omai-engine/nn'
import { take, toFlat, type Value } from 'omai-engine/tensor'
import { bareChart, colouredNodes, segmentsCurve, sequentialColour } from '../../_shared/graph-drawing'
import {
  AUTHORS,
  EDGE_NAMES,
  edgePosition,
  FEATURES,
  HYPEREDGES,
  POSITIONS,
  type Hyperedges,
  type Structure,
} from './coauthors'

type View = 'hypergraph' | 'clique'
const X = FEATURES.map((f) => [f])
const fmt = (v: number) => formatNumber(Number(v.toFixed(2)))

/**
 * One two-stage mean pass over the star expansion (every membership a node–hyperedge edge): each hyperedge averages
 * its members (node to hyperedge), then each node averages its hyperedges (hyperedge to node), both as mean
 * aggregations of messages along the memberships.
 */
function hypergraphMeanPass(x: Value | number[][], edges: Hyperedges): { edges: Value; nodes: Value } {
  const members = edges.flatMap((e) => e)
  const edgeOf = edges.flatMap((e, k) => e.map(() => k))
  const edgeValues = aggregate(take(x, members, 0), edgeOf, edges.length, 'mean')
  return { edges: edgeValues, nodes: aggregate(take(edgeValues, edgeOf, 0), members, AUTHORS, 'mean') }
}

/** The clique expansion: every two members of a hyperedge joined by one edge (a pair in several hyperedges once). */
const cliqueExpansion = (edges: Hyperedges) =>
  graph(
    edges.flatMap((e) => e.flatMap((u, i) => e.slice(i + 1).map((w) => [u, w] as const))),
    { nodes: AUTHORS },
  )

const STRUCTURES: { value: Structure; label: string }[] = [
  { value: 'papers', label: 'three papers: {1,2,3}, {3,4}, {4,5,6}' },
  { value: 'split', label: 'first paper split into {1,2}, {2,3}, {1,3}' },
]
const VIEWS: { value: View; label: string }[] = [
  { value: 'hypergraph', label: 'two-stage (hypergraph)' },
  { value: 'clique', label: 'clique expansion' },
]
const RANGE = { x: [-0.8, 5.6] as [number, number], y: [-1.6, 1.8] as [number, number] }

/**
 * Two-stage message passing on a small co-authorship hypergraph, node to hyperedge then hyperedge to node, against one
 * round of mean aggregation on its clique expansion.
 */
export function HypergraphMessages() {
  const { values: state, set } = useParams({ structure: 'papers' as Structure, view: 'hypergraph' as View, author: 3 })
  const t = useTokens()
  const pb = usePlayback(3, { fps: 60 })
  const step = Math.min(pb.frame, 2)
  const edges = HYPEREDGES[state.structure]
  const names = EDGE_NAMES[state.structure]

  const results = useMemo(() => {
    const pass = hypergraphMeanPass(X, edges)
    const clique = cliqueExpansion(edges)
    return {
      edgeValues: toFlat(pass.edges),
      twoStage: toFlat(pass.nodes),
      cliqueGraph: clique,
      clique: toFlat(propagate(clique, X, { kind: 'rw', selfLoops: true })),
    }
  }, [edges])

  const hyper = state.view === 'hypergraph'
  const v = state.author - 1

  const build = useCallback(
    (fig: Figure) => {
      const shownNodes = step < 2 ? FEATURES : hyper ? results.twoStage : results.clique
      const nodeColours = shownNodes.map((x) => sequentialColour((x - 1) / 5))
      const edgeAt = edges.map(edgePosition)
      const touching = edges.map((e) => e.includes(v))
      const segments = hyper
        ? edges.flatMap((e, k) => e.map((u) => ({ from: POSITIONS[u], to: edgeAt[k] })))
        : results.cliqueGraph.edges.map((e) => ({ from: POSITIONS[e.source], to: POSITIONS[e.target] }))
      return bareChart(
        fig,
        [
          lines([
            {
              name: hyper ? 'membership' : 'clique edge',
              ...segmentsCurve(segments),
              colour: t.muted,
              width: 1.5,
            },
          ]),
          points([
            ...(hyper
              ? [
                  {
                    name: 'paper (hyperedge)',
                    x: edgeAt.map((p) => p[0]),
                    y: edgeAt.map((p) => p[1]),
                    symbol: 'rect',
                    colour: t.tab0,
                    size: step === 1 ? 22 : 14,
                    labels: names.map((n, k) =>
                      step >= 1 ? `${n}: ${fmt(results.edgeValues[k])}${touching[k] ? ' *' : ''}` : n,
                    ),
                    labelColour: t.fg,
                  },
                ]
              : []),
            { name: `author ${state.author}`, x: [POSITIONS[v][0]], y: [POSITIONS[v][1]], colour: t.fg, size: 34 },
            ...colouredNodes(POSITIONS, nodeColours, {
              name: 'author',
              size: 24,
              labels: shownNodes.map((x, i) => `${i + 1}: ${fmt(x)}`),
              labelColour: t.fg,
            }),
          ]),
        ],
        RANGE,
      )
    },
    [step, hyper, results, edges, names, v, state.author, t],
  )

  const stageText = hyper
    ? [
        'features',
        'node → hyperedge: each paper averages its authors',
        'hyperedge → node: each author averages its papers',
      ][step]
    : ['features', 'messages along the clique edges', 'each author averages itself and its clique neighbours'][step]

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Hyperedges against their clique expansion"
      playback={pb}
      controls={
        <>
          <Select
            label="hypergraph"
            value={state.structure}
            options={STRUCTURES}
            onChange={(s) => set({ structure: s })}
          />
          <Select label="message passing on" value={state.view} options={VIEWS} onChange={(s) => set({ view: s })} />
          <NumberField
            label="inspect author"
            value={state.author}
            onChange={(a) => set({ author: a })}
            min={1}
            max={AUTHORS}
            step={1}
            integer
          />
          <div className="w-full">
            <Player controller={pb} stamp={(s) => ['start', 'stage 1', 'stage 2'][s] ?? ''} />
          </div>
        </>
      }
      caption={`Six authors with features 1 to 6 (circles, labelled with their current value). In the hypergraph view each paper is a square joined to its authors, the star expansion: stage 1 averages each paper's authors into the square, stage 2 averages each author's papers back. In the clique view every two co-authors are joined by an edge and one round averages each author with its neighbours. Step with the player; ${stageText}. From stage 1 on, the papers of the inspected author carry a star. Switching to the split hypergraph replaces the paper {1,2,3} by three two-author papers: the clique expansion does not change, so neither does its output, while the two-stage output of authors 1 and 3 does.`}
      readouts={[
        { label: `author ${state.author}: two-stage`, value: fmt(results.twoStage[v]) },
        { label: `author ${state.author}: clique expansion`, value: fmt(results.clique[v]) },
        {
          label: 'incidences / clique edges',
          value: `${edges.reduce((s, e) => s + e.length, 0)} / ${results.cliqueGraph.edges.length}`,
        },
      ]}
    >
      <div className="mx-auto w-full max-w-xl">
        <ResponsiveChart aspect={576 / 300} build={build} />
      </div>
    </FigureFrame>
  )
}
