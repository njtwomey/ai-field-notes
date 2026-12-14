import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Diagram } from '@/components/diagram/Diagram'
import type { DiagramSpec } from '@/components/diagram/types'
import { cn } from '@/lib/utils'
import { edgeAtom, reachability, sweepEdge, type Edge } from '../_shared/reachability'

const NODES: Record<string, { x: number; y: number }> = {
  a: { x: 0, y: 1.6 },
  b: { x: 3, y: 0 },
  c: { x: 3, y: 3.2 },
  d: { x: 6, y: 0 },
  e: { x: 6, y: 3.2 },
}
const EDGES: readonly Pick<Edge, 'from' | 'to'>[] = [
  { from: 'a', to: 'b' },
  { from: 'a', to: 'c' },
  { from: 'b', to: 'c' },
  { from: 'b', to: 'd' },
  { from: 'c', to: 'd' },
  { from: 'c', to: 'e' },
  { from: 'd', to: 'e' },
]
const KEYS = ['ab', 'ac', 'bc', 'bd', 'cd', 'ce', 'de'] as const
type EdgeKey = (typeof KEYS)[number]
const QUERIES = [
  { value: 'a-d', label: 'path(a, d)' },
  { value: 'a-e', label: 'path(a, e)' },
  { value: 'b-e', label: 'path(b, e)' },
  { value: 'a-c', label: 'path(a, c)' },
]
const GRID = Array.from({ length: 21 }, (_, i) => i / 20)
const fmt = (v: number) => formatNumber(v, { digits: 3 })

/**
 * Reachability in a ProbLog program over a five-node probabilistic graph: the query's proofs, its exact probability
 * against the sum of the proofs and the best proof, the check by enumerating all 128 worlds, and the probability as a
 * function of one edge's probability, which is a straight line.
 */
export function PathQuery() {
  const t = useTokens()
  const { values, set } = useParams({
    query: 'a-d' as string,
    edge: 'ab' as EdgeKey,
    ab: 0.8,
    ac: 0.5,
    bc: 0.6,
    bd: 0.4,
    cd: 0.7,
    ce: 0.3,
    de: 0.9,
  })
  const [chosen, setChosen] = useState<number | null>(null)
  const [from, to] = values.query.split('-') as [string, string]
  const edges: Edge[] = useMemo(() => EDGES.map((e, i) => ({ ...e, p: values[KEYS[i] ?? 'ab'] })), [values])
  const k = KEYS.indexOf(values.edge)
  const r = useMemo(() => reachability(edges, from, to), [edges, from, to])
  const sweep = useMemo(() => sweepEdge(edges, k, from, to, GRID), [edges, k, from, to])
  const proof = chosen !== null && chosen < r.proofs.length ? r.proofs[chosen] : null

  const spec: DiagramSpec = useMemo(
    () => ({
      unit: 44,
      nodes: Object.entries(NODES).map(([id, p]) => ({
        id,
        x: p.x,
        y: p.y,
        shape: 'circle' as const,
        label: id,
        tone: 'ink' as const,
        highlight: id === from || id === to,
      })),
      edges: edges.map((e, i) => ({
        from: e.from,
        to: e.to,
        route: 'straight' as const,
        label: fmt(e.p),
        tone: i === k ? 0 : ('neutral' as const),
        highlight: proof ? proof.edges.includes(i) : false,
        dashed: e.p < 0.5,
      })),
    }),
    [edges, k, from, to, proof],
  )

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'P(query): exact', x: GRID, y: sweep.probability, colour: t.tab0, width: 2.5 },
            {
              name: 'sum of proof probabilities',
              x: GRID,
              y: sweep.proofSum,
              colour: t.tab1,
              width: 1.5,
              dash: 'dashed',
            },
            { name: 'most probable proof', x: GRID, y: sweep.bestProof, colour: t.tab2, width: 1.5, dash: 'dashed' },
          ]),
          points([
            {
              name: 'this program',
              x: [edges[k]?.p ?? 0],
              y: [r.probability],
              colour: t.fg,
              symbol: 'diamond',
              size: 10,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: `probability of ${edgeAtom(EDGES[k] ?? { from: 'a', to: 'b' })}`, limits: [0, 1] },
          y: { label: 'probability', limits: [0, 1.5] },
        },
      ),
    [sweep, edges, k, r, t],
  )

  const edgeOptions = KEYS.map((key, i) => ({ value: key, label: edgeAtom(EDGES[i] ?? { from: 'a', to: 'b' }) }))
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A path query on a probabilistic graph"
      caption="Each edge of the graph is a probabilistic fact p::edge(X, Y), present independently with the probability on it (dashed below 0.5); the rules path(X, Y) :- edge(X, Y) and path(X, Y) :- edge(X, Z), path(Z, Y) are certain. A proof of the query is a set of edges that forms a path; click one in the list to highlight its edges. The query's probability is the probability that at least one proof holds, computed by weighted model counting and checked by summing the probabilities of every world of the $2^7 = 128$ that contains a proof. The chart varies the chosen edge (blue in the graph): the exact probability (blue) is a straight line in each fact's probability, and the ink diamond marks the current program. The sum of the proof probabilities (orange) counts worlds with several proofs more than once and can exceed 1; the most probable proof alone (green dashed) is a lower bound."
      controls={
        <>
          <Select
            label="query"
            value={values.query}
            onChange={(v) => {
              set({ query: v })
              setChosen(null)
            }}
            options={QUERIES}
          />
          <Select
            label="edge"
            value={values.edge}
            onChange={(v) => set({ edge: v as EdgeKey })}
            options={edgeOptions}
          />
          <NumberField
            label="its probability"
            value={values[values.edge]}
            onChange={(v) => set({ [values.edge]: v } as Partial<Record<EdgeKey, number>>)}
            min={0}
            max={1}
            step={0.05}
          />
        </>
      }
      readouts={[
        { label: 'P(query), weighted model count', value: fmt(r.probability) },
        { label: `P(query), ${r.provingWorlds} of ${r.worlds} worlds`, value: fmt(r.enumerated) },
        { label: 'sum of proof probabilities', value: fmt(r.proofSum) },
        { label: 'most probable proof', value: fmt(r.bestProof) },
      ]}
    >
      <div className="grid gap-3 md:grid-cols-[minmax(0,3fr)_minmax(0,2fr)]">
        <Diagram spec={spec} ariaLabel="A five-node directed graph with a probability on each edge" />
        <div className="flex flex-col gap-1 text-left text-xs">
          <div className="text-muted-foreground">{r.proofs.length} proofs of the query</div>
          {r.proofs.map((p, i) => (
            <button
              key={p.edges.join('-')}
              type="button"
              onClick={() => setChosen(chosen === i ? null : i)}
              className={cn(
                'rounded border px-1.5 py-0.5 text-left font-mono',
                chosen === i && 'bg-muted font-semibold',
              )}
            >
              {p.edges.map((e) => edgeAtom(EDGES[e] ?? { from: '?', to: '?' })).join(', ')}: {fmt(p.probability)}
            </button>
          ))}
        </div>
      </div>
      <ResponsiveChart aspect={720 / 260} narrowAspect={1.3} build={build} />
    </FigureFrame>
  )
}
