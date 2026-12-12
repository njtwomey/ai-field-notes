import { useCallback, useEffect, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  chain,
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  onGrid,
  Player,
  ResponsiveChart,
  useParams,
  usePlayback,
  useTokens,
} from 'omai-render/react'
import { nearest, type P } from '../_shared/geometry'
import { build, search } from './hnsw'
import { Generator } from 'omai-engine/random'
import { item } from 'omai-engine/tensor'

const N = 180
const M = 4
const EF_CONSTRUCTION = 24
const RANGE: [number, number] = [-4.2, 4.2]

/** HNSW on 180 random points in the plane: the layers, and a query's greedy descent through them. */
export function HnswSearch() {
  const t = useTokens()
  const { values, set } = useParams({ ef: 4, qx: 2.3, qy: -1.9 })
  const query: P = useMemo(() => [values.qx, values.qy], [values.qx, values.qy])

  const graph = useMemo(() => {
    const g = new Generator(5)
    const pts = Array.from({ length: N }, (): P => [8 * item(g.uniform([])) - 4, 8 * item(g.uniform([])) - 4])
    return build(pts, M, EF_CONSTRUCTION, 17)
  }, [])
  const run = useMemo(() => search(graph, query, values.ef), [graph, query, values.ef])
  const last = run.steps.length - 1
  // The step shown jumps to the end of the search whenever the query or ef changes: a new query shows its whole search.
  const pb = usePlayback(last + 1, { fps: 60 })
  const { pause, seek } = pb
  useEffect(() => {
    pause()
    seek(last)
  }, [run, last, pause, seek])
  const shown = Math.min(pb.frame, last)
  const step = run.steps[shown]
  const layer = step.layer
  const truth = nearest(graph.points, query)
  const foundTop = run.result[0]
  const layerCounts = graph.links.map((_, l) => graph.level.filter((v) => v >= l).length)

  const buildPlot = useCallback(
    (fig: Figure) => {
      // Each undirected edge of the layer once, as one curve broken by NaN.
      const ex: number[] = []
      const ey: number[] = []
      graph.links[layer].forEach((ns, i) =>
        ns
          .filter((j) => j > i || !graph.links[layer][j].includes(i))
          .forEach((j) => {
            ex.push(graph.points[i][0], graph.points[j][0], NaN)
            ey.push(graph.points[i][1], graph.points[j][1], NaN)
          }),
      )
      const onLayer = graph.points.flatMap((p, i) => (graph.level[i] >= layer ? [p] : []))
      const offLayer = graph.points.flatMap((p, i) => (graph.level[i] < layer ? [p] : []))
      const path = run.steps.slice(0, shown + 1).map((s) => graph.points[s.node])
      const evaluated = step.evaluated.map((i) => graph.points[i])
      const xy = (ps: P[]) => ({ x: ps.map((p) => p[0]), y: ps.map((p) => p[1]) })
      return cartesian(
        [
          lines([{ name: `edges of layer ${layer}`, x: ex, y: ey, colour: t.muted, width: 1, opacity: 0.6 }]),
          points([
            { name: 'not on this layer', ...xy(offLayer), colour: t.muted, size: 5 },
            { name: `on layer ${layer}`, ...xy(onLayer), colour: t.tab0 },
            { name: 'distance computed', ...xy(evaluated), colour: t.tab1 },
            { name: 'true nearest', ...xy([graph.points[truth]]), colour: t.tab2, size: 10 },
          ]),
          lines([{ name: 'expanded nodes', ...xy(path), colour: t.fg, width: 2, markers: true }]),
        ],
        { figure: fig, aspect: 'equal', x: { label: 'x₁', limits: RANGE }, y: { label: 'x₂', limits: RANGE } },
      )
    },
    [graph, layer, run, shown, step, truth, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="HNSW: greedy descent through the layers"
      caption={`${N} points inserted with M = ${M} links per node (${2 * M} on layer 0) and efConstruction = ${EF_CONSTRUCTION}. Layer sizes from the top: ${[...layerCounts].reverse().join(', ')}. The search starts at the entry point on the top layer, moves greedily to whichever neighbour is closest to the query, drops a layer when no neighbour is closer, and finishes with a beam of width ef on layer 0. Drag the query; step through the search with the player. Grey lines are the edges of the layer being searched.`}
      playback={pb}
      controls={
        <>
          <NumberField
            label="beam width on layer 0, ef"
            value={values.ef}
            onChange={(v) => set({ ef: v })}
            min={1}
            max={24}
            step={1}
            integer
            ladder={[1, 4, 8, 24]}
          />
          <div className="w-full" aria-label="step">
            <Player controller={pb} stamp={(v) => String(v + 1)} />
          </div>
        </>
      }
      readouts={[
        { label: 'step', value: `${shown + 1} of ${last + 1}` },
        { label: 'layer', value: String(layer) },
        { label: 'distance computations', value: `${step.evaluated.length} of ${N}` },
        { label: 'full search finds the true nearest', value: foundTop === truth ? 'yes' : 'no' },
      ]}
    >
      <div className="mx-auto w-full max-w-lg">
        <ResponsiveChart
          square
          build={buildPlot}
          overlay={
            <DraggablePoints
              points={[query]}
              constrain={chain(onGrid(0.05), inBox(RANGE, RANGE))}
              colour={t.fg}
              labels={['query']}
              onChange={(moved) => {
                const q = moved[0]
                if (q) set({ qx: Number(q[0].toFixed(2)), qy: Number(q[1].toFixed(2)) })
              }}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
