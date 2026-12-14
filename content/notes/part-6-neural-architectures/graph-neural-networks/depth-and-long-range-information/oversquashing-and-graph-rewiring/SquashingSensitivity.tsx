import { useCallback, useMemo } from 'react'
import palette from '@design/palette.json'
import { cartesian, type Curve, lines, points, type PointSet } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber, interpolateColours } from 'omai-render/theme'
import {
  barbellGraph,
  cheegerConstant,
  dijkstra,
  graph,
  normalisedAdjacency,
  spectralGap,
  type Graph,
} from 'omai-engine/graph'
import { matrixPower } from 'omai-engine/numerics/linalg'
import { toArray } from 'omai-engine/tensor'
import { fosrRewire, withVirtualNode } from '../_shared/rewiring'

const CLIQUE = 5
const PATH = 3
const BARBELL = barbellGraph(CLIQUE, PATH)
const N = BARBELL.n
const EDGES = BARBELL.edges.map((e): [number, number] => [e.source, e.target])
const MAX_DEPTH = 16
const VIRTUAL_POS: [number, number] = [0, 1.9]
/** log10 sensitivities below this are drawn at the pale end of the scale. */
const FLOOR = -6
type Repair = 'none' | 'virtual' | 'fosr'
const REPAIRS: { value: Repair; label: string }[] = [
  { value: 'none', label: 'original graph' },
  { value: 'virtual', label: 'add a virtual node' },
  { value: 'fosr', label: 'add edges by FoSR' },
]

/**
 * A left-to-right drawing of the barbell: each clique on a unit circle with its attachment node facing the path,
 * the path nodes one unit apart between them.
 */
function barbellLayout(c: number, p: number): [number, number][] {
  const half = (p + 1) / 2
  const pos: [number, number][] = new Array(2 * c + p)
  for (let i = 0; i < c; i++) {
    const t = (2 * Math.PI * (i - (c - 1))) / c
    pos[i] = [-half - 1 + Math.cos(t), Math.sin(t)]
    const s = Math.PI + (2 * Math.PI * i) / c
    pos[c + p + i] = [half + 1 + Math.cos(s), Math.sin(s)]
  }
  for (let k = 0; k < p; k++) pos[c + k] = [-half + (k + 1), 0]
  return pos
}
const POS = barbellLayout(CLIQUE, PATH)

/** The barbell with a virtual node N joined to every node. */
const WITH_VIRTUAL = withVirtualNode(EDGES, N)

/**
 * The powers Â⁰ … Â^MAX_DEPTH of the symmetric GCN matrix with self-loops: entry (v, u) of Âʳ is the sensitivity of
 * node v to node u through r layers.
 */
const gcnPowers = (g: Graph) => {
  const a = normalisedAdjacency(g, { selfLoops: true })
  return Array.from({ length: MAX_DEPTH + 1 }, (_, r) => toArray(matrixPower(a, r)) as number[][])
}

/** Edges as one curve, each segment followed by a break. */
const segments = (es: readonly (readonly [number, number])[], at: (i: number) => [number, number]) => ({
  x: es.flatMap(([a, b]) => [at(a)[0], at(b)[0], NaN]),
  y: es.flatMap(([a, b]) => [at(a)[1], at(b)[1], NaN]),
})

/** The drawn node nearest a point. */
const nearest = (p: readonly [number, number]) => {
  let best = 0
  for (let i = 1; i < N; i++)
    if (Math.hypot(POS[i][0] - p[0], POS[i][1] - p[1]) < Math.hypot(POS[best][0] - p[0], POS[best][1] - p[1])) best = i
  return best
}

/** Sensitivity of one node to every other through the powers of Â, on a barbell, with and without repairs. */
export function SquashingSensitivity() {
  const { values: state, set } = useParams({ repair: 'none' as Repair, added: 2, depth: 6, target: N - 1 })
  const t = useTokens()

  const versions = useMemo(() => {
    const added = fosrRewire(EDGES, N, state.added)
    const graphs: Record<Repair, Graph> = {
      none: BARBELL,
      virtual: WITH_VIRTUAL,
      fosr: graph([...EDGES, ...added], { nodes: N }),
    }
    // The spectral gap 1 − λ₂ of the random walk on each graph.
    const gaps = {
      none: spectralGap(graphs.none),
      virtual: spectralGap(graphs.virtual),
      fosr: spectralGap(graphs.fosr),
    }
    const cheeger = {
      none: cheegerConstant(graphs.none).value,
      virtual: cheegerConstant(graphs.virtual).value,
      fosr: cheegerConstant(graphs.fosr).value,
    }
    const powers = { none: gcnPowers(graphs.none), virtual: gcnPowers(graphs.virtual), fosr: gcnPowers(graphs.fosr) }
    return { graphs, added, gaps, cheeger, powers }
  }, [state.added])

  const v = Math.round(state.target)
  const far = useMemo(() => {
    const d = Array.from(dijkstra(BARBELL, v, { weighted: false }).distance)
    const max = Math.max(...d)
    return { node: d.indexOf(max), distance: max }
  }, [v])

  const curves = useMemo(() => {
    const out = {} as Record<Repair, number[]>
    for (const r of ['none', 'virtual', 'fosr'] as Repair[]) {
      out[r] = versions.powers[r].map((p) => (p[v][far.node] > 0 ? p[v][far.node] : NaN))
    }
    return out
  }, [versions, v, far.node])

  const shown = useMemo(() => versions.powers[state.repair][state.depth][v], [versions, state.repair, v, state.depth])

  const buildGraph = useCallback(
    (fig: Figure) => {
      const at = (i: number): [number, number] => (i === N ? VIRTUAL_POS : POS[i])
      const logs = Array.from({ length: N }, (_, u) => (shown[u] > 0 ? Math.log10(shown[u]) : -Infinity))
      const colourOf = (l: number) =>
        interpolateColours(palette.sequential, Number.isFinite(l) ? Math.min(1, Math.max(0, (l - FLOOR) / -FLOOR)) : 0)
      const edgeCurves: Curve[] = [{ name: 'edges', ...segments(EDGES, at), colour: t.fgSecondary, width: 1.5 }]
      if (state.repair === 'virtual')
        edgeCurves.push({
          name: 'virtual edges',
          ...segments(
            Array.from({ length: N }, (_, i) => [i, N] as const),
            at,
          ),
          colour: t.muted,
          width: 1,
          dash: 'dashed',
        })
      if (state.repair === 'fosr' && versions.added.length > 0)
        edgeCurves.push({
          name: 'added edges',
          ...segments(versions.added, at),
          colour: t.tab1,
          width: 2,
          dash: 'dashed',
        })
      const sets: PointSet[] = []
      if (state.repair === 'virtual')
        sets.push({
          name: 'virtual node',
          x: [VIRTUAL_POS[0]],
          y: [VIRTUAL_POS[1]],
          colour: t.muted,
          size: 14,
          labels: ['virtual'],
        })
      // The target: an ink disc under its node, so it shows as a ring.
      sets.push({ name: 'target', x: [POS[v][0]], y: [POS[v][1]], colour: t.fg, size: 24 })
      POS.forEach((p, u) =>
        sets.push({
          name: 'nodes',
          x: [p[0]],
          y: [p[1]],
          colour: colourOf(logs[u]),
          labels: [Number.isFinite(logs[u]) ? logs[u].toFixed(1) : '0'],
          labelColour: t.fg,
          size: 15,
        }),
      )
      return cartesian([lines(edgeCurves), points(sets)], {
        figure: fig,
        title:
          state.repair === 'fosr'
            ? `FoSR, ${state.added} edges`
            : state.repair === 'virtual'
              ? 'virtual node'
              : 'original',
        aspect: 'equal',
        legend: false,
        x: { show: false, splitLine: false, limits: [-4.6, 4.6] },
        y: { show: false, splitLine: false, limits: [-1.5, 2.4] },
      })
    },
    [shown, state.repair, state.added, versions, v, t],
  )
  const buildCurves = useCallback(
    (fig: Figure) => {
      const depths = Array.from({ length: MAX_DEPTH + 1 }, (_, r) => r)
      const all = [...curves.none, ...curves.virtual, ...curves.fosr].filter((x) => x > 0)
      const lo = all.length ? 10 ** Math.floor(Math.log10(Math.min(...all))) : 1e-6
      const hi = all.length ? 10 ** Math.ceil(Math.log10(Math.max(...all))) : 1
      return cartesian(
        [
          lines([
            { name: 'original', x: depths, y: curves.none, colour: t.tab0, markers: true },
            { name: 'virtual node', x: depths, y: curves.virtual, colour: t.tab1, markers: true },
            { name: `FoSR, ${state.added} edges`, x: depths, y: curves.fosr, colour: t.tab2, markers: true },
          ]),
        ],
        {
          figure: fig,
          title: `sensitivity of node ${v} to node ${far.node}`,
          x: { label: 'layers r', limits: [0, MAX_DEPTH] },
          y: { label: '$(\\hat{A}^r)_{vu}$', scale: 'log', limits: [lo, hi] },
        },
      )
    },
    [curves, state.added, v, far.node, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Oversquashing on a barbell graph"
      controls={
        <>
          <Select label="repair" value={state.repair} options={REPAIRS} onChange={(r) => set({ repair: r })} />
          {state.repair === 'fosr' && (
            <NumberField
              label="FoSR edges added"
              value={state.added}
              onChange={(k) => set({ added: k })}
              min={1}
              max={8}
              step={1}
              integer
            />
          )}
          <NumberField
            label="layers $r$"
            value={state.depth}
            onChange={(r) => set({ depth: r })}
            min={1}
            max={MAX_DEPTH}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'farthest node u from v (original graph)', value: `${far.node} at distance ${far.distance}` },
        { label: `$(\\hat{A}^r)_{vu}$ at $r = ${state.depth}$`, value: formatNumber(shown[far.node]) },
        { label: 'spectral gap $\\lambda_1$', value: formatNumber(versions.gaps[state.repair]) },
        { label: 'Cheeger constant h', value: formatNumber(versions.cheeger[state.repair]) },
        ...(state.repair === 'fosr'
          ? [{ label: 'added edges', value: versions.added.map(([a, b]) => `${a}–${b}`).join(', ') }]
          : []),
      ]}
      caption="Two 5-node cliques joined by a path of three nodes. Each node $u$ is labelled and coloured by $\log_{10} (\hat{A}^r)_{vu}$, the entry of the $r$-th power of the GCN matrix that bounds how much the input at $u$ can change the output of an $r$-layer network at the target node $v$ (pale: insensitive, '0': out of reach). Drag the ringed target to another node. Right: the entry for the node farthest from $v$ against depth, for the original graph and both repairs. On the original graph the far clique enters only at $r$ equal to the distance, with a value near $2 \cdot 10^{-4}$, and grows slowly because every message crosses the single path. A virtual node joined to all 13 nodes brings every pair within two hops; FoSR adds edges between the two sides of the weakest cut, chosen from the second eigenvector of the normalised adjacency, and raises the spectral gap."
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-[3fr_2fr]">
        <ResponsiveChart
          className="min-w-0"
          aspect={430 / 300}
          build={buildGraph}
          overlay={
            <DraggablePoints
              points={[POS[v]]}
              colour={t.tab3}
              labels={['v']}
              onChange={(pts) => {
                const p = pts[0]
                if (p) set({ target: nearest(p) })
              }}
            />
          }
        />
        <ResponsiveChart className="min-w-0" aspect={290 / 300} build={buildCurves} />
      </div>
    </FigureFrame>
  )
}
