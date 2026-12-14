import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  NumberField,
  onSegment,
  ResponsiveChart,
  useJob,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import { balancedTreeOf, distortion, geodesicArc, sarkarEmbedding } from '../_shared/hyperbolic'
import type { EuclideanSweepInput, EuclideanSweepResult } from './distortion.stage'

const DIMENSIONS = [1, 2, 3, 4, 5, 6, 7, 8]
const MAX_NODES = 160
const TAU_RANGE: [number, number] = [0.5, 8]
const nodesOf = (b: number, h: number) => (b ** (h + 1) - 1) / (b - 1)
/** The deepest balanced tree with this branching factor that has at most MAX_NODES nodes. */
const deepestFor = (b: number) => {
  let h = 1
  while (nodesOf(b, h + 1) <= MAX_NODES) h++
  return h
}
const CIRCLE = Array.from({ length: 181 }, (_, k) => (2 * Math.PI * k) / 180)
const DISC_LIMITS: [number, number] = [-1.06, 1.06]
const fmt = (v: number) => (Number.isFinite(v) ? formatNumber(v, { digits: 3 }) : '—')

/** The last finished result of a job, kept while a new one runs. */
function useLastResult<R>(result: R | undefined): R | undefined {
  const [held, setHeld] = useState<R | undefined>(undefined)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

/** Edges as one polyline with gaps, from a function that draws each edge. */
function edgePaths(edges: readonly [number, number][], draw: (a: number, b: number) => { x: number[]; y: number[] }) {
  const x: number[] = []
  const y: number[] = []
  for (const [a, b] of edges) {
    const p = draw(a, b)
    x.push(...p.x, Number.NaN)
    y.push(...p.y, Number.NaN)
  }
  return { x, y }
}

/**
 * A balanced tree laid out in the Poincaré disc by Sarkar's construction (every edge of hyperbolic length tau) and in
 * the Euclidean plane by metric MDS of its hop distances, with the distortion of each, and the distortion of MDS as the
 * Euclidean dimension grows.
 */
export function TreeDistortion() {
  const t = useTokens()
  const { values, set } = useParams({ branching: 3, depth: 3, tau: 3 })
  const branching = values.branching
  const depth = Math.min(values.depth, deepestFor(branching))
  const tau = values.tau

  const tree = useMemo(() => balancedTreeOf(branching, depth), [branching, depth])
  const isLeaf = useMemo(() => tree.children.map((c) => c.length === 0), [tree])
  const disc = useMemo(() => sarkarEmbedding(tree, tau), [tree, tau])
  const hyperbolic = useMemo(() => distortion(tree.distances, disc, 'poincare'), [tree, disc])
  const gap = useMemo(
    () => Math.min(...disc.filter((_, v) => isLeaf[v]).map((z) => 1 - Math.hypot(z[0], z[1]))),
    [disc, isLeaf],
  )

  const stages = useMemo(() => {
    const input: EuclideanSweepInput = { branching, depth, dimensions: DIMENSIONS, seed: 1 }
    return [
      contentStage<undefined, EuclideanSweepResult>({
        name: 'metric MDS in 1 to 8 dimensions',
        module: 'hyperbolic-and-non-euclidean-embeddings/distortion',
        fn: 'euclideanSweep',
        input: () => input,
      }),
    ]
  }, [branching, depth])
  const job = useJob<EuclideanSweepResult>({ stages, inputs: [branching, depth] })
  const sweep = useLastResult(job.phase === 'done' ? job.result : undefined)
  const stale = job.phase === 'running'
  const planeIndex = sweep ? sweep.dimensions.indexOf(2) : -1
  const matched = sweep ? sweep.dimensions.find((_, j) => sweep.average[j] <= hyperbolic.average) : undefined

  const nodeLayers = useCallback(
    (z: readonly (readonly number[])[], leaf: readonly boolean[], opacity: number) => {
      const pick = (want: boolean) => z.map((_, v) => v).filter((v) => v > 0 && leaf[v] === want)
      const internal = pick(false)
      const leaves = pick(true)
      return points(
        [
          ...(internal.length > 0
            ? [
                {
                  name: 'internal node',
                  x: internal.map((v) => z[v][0]),
                  y: internal.map((v) => z[v][1]),
                  colour: t.tab0,
                  size: 7,
                  opacity,
                },
              ]
            : []),
          {
            name: 'leaf',
            x: leaves.map((v) => z[v][0]),
            y: leaves.map((v) => z[v][1]),
            colour: t.tab1,
            size: 5,
            opacity,
          },
          { name: 'root', x: [z[0][0]], y: [z[0][1]], colour: t.fg, symbol: 'diamond', size: 11, opacity },
        ].filter((s) => s.x.length > 0),
      )
    },
    [t],
  )

  const buildDisc = useCallback(
    (fig: Figure) => {
      const arcs = edgePaths(tree.edges, (a, b) => geodesicArc(disc[a], disc[b], 20))
      return cartesian(
        [
          lines([
            {
              name: 'boundary $\\|z\\| = 1$',
              x: CIRCLE.map(Math.cos),
              y: CIRCLE.map(Math.sin),
              colour: t.muted,
              width: 1,
            },
            { name: 'edge (geodesic)', x: arcs.x, y: arcs.y, colour: t.muted, width: 0.8, opacity: 0.7 },
          ]),
          nodeLayers(disc, isLeaf, 1),
        ],
        {
          figure: fig,
          title: `Poincaré disc, every edge of length $\\tau = ${formatNumber(tau)}$`,
          aspect: 'equal',
          legend: false,
          x: { show: false, splitLine: false, limits: DISC_LIMITS },
          y: { show: false, splitLine: false, limits: DISC_LIMITS },
        },
      )
    },
    [tree, disc, isLeaf, tau, nodeLayers, t],
  )

  const buildPlane = useCallback(
    (fig: Figure) => {
      const plane = sweep?.plane ?? []
      const leaf = sweep?.isLeaf ?? []
      const opacity = stale ? 0.4 : 1
      const segments = sweep
        ? edgePaths(sweep.edges, (a, b) => ({ x: [plane[a][0], plane[b][0]], y: [plane[a][1], plane[b][1]] }))
        : { x: [], y: [] }
      return cartesian(
        [
          lines([{ name: 'edge', x: segments.x, y: segments.y, colour: t.muted, width: 0.8, opacity: 0.7 * opacity }]),
          ...(plane.length > 0 ? [nodeLayers(plane, leaf, opacity)] : []),
        ],
        {
          figure: fig,
          title: 'Euclidean plane, metric MDS of the hop distances',
          aspect: 'equal',
          legend: false,
          x: { show: false, splitLine: false },
          y: { show: false, splitLine: false },
        },
      )
    },
    [sweep, stale, nodeLayers, t],
  )

  const buildCurve = useCallback(
    (fig: Figure) => {
      const top = Math.max(0.05, ...(sweep?.average ?? []), hyperbolic.average) * 1.1
      return cartesian(
        [
          lines([
            {
              name: 'Poincaré disc, 2 dimensions',
              x: [0.5, DIMENSIONS.length + 0.5],
              y: [hyperbolic.average, hyperbolic.average],
              colour: t.fg,
              dash: 'dashed',
              width: 1,
            },
            ...(sweep
              ? [
                  {
                    name: 'Euclidean, metric MDS',
                    x: sweep.dimensions,
                    y: sweep.average,
                    colour: t.tab0,
                    width: 2,
                    markers: true,
                    opacity: stale ? 0.4 : 1,
                  },
                ]
              : []),
          ]),
          points([
            {
              name: 'Poincaré disc, 2 dimensions',
              x: [2],
              y: [hyperbolic.average],
              colour: t.fg,
              symbol: 'diamond',
              size: 11,
            },
          ]),
        ],
        {
          figure: fig,
          title: 'average distortion against dimension',
          x: { label: 'dimension $d$', limits: [0.5, DIMENSIONS.length + 0.5], ticks: { interval: 1 } },
          y: { label: 'average distortion', limits: [0, top] },
        },
      )
    },
    [sweep, stale, hyperbolic, t],
  )

  const handle = useMemo(() => [[disc[1]?.[0] ?? Math.tanh(tau / 2), 0] as [number, number]], [disc, tau])

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A tree in the hyperbolic disc and in the plane"
      caption={`A balanced tree with ${tree.n} nodes (branching ${branching}, depth ${depth}; root as an ink diamond, internal nodes blue, leaves orange). Left: Sarkar's construction in the Poincaré disc. The root sits at the centre, every edge is a geodesic arc of hyperbolic length $\\tau$, and the children of each node are spread evenly in angle around it. Drag the root's first child along its ray, or type $\\tau$, to lengthen every edge. Right: the best two-dimensional Euclidean layout by metric MDS (stress on the hop distances), computed in the worker. Siblings deep in the tree crowd together because the plane runs out of room. Below: the average distortion, the mean relative error of all pairwise distances after the best uniform rescaling, of MDS in 1 to 8 dimensions against the disc's in 2. A longer $\\tau$ lowers the disc's distortion and pushes the leaves towards the boundary: their gap $1 - \\|z\\|$ shrinks roughly like $\\exp(-\\tau \\cdot \\mathrm{depth})$. Near $\\tau \\cdot \\mathrm{depth} = 40$ the gap falls below the spacing of 64-bit floats near 1, about $10^{-16}$, and the distortion jumps.${stale ? ` (Running MDS: ${Math.round(100 * job.progress)}%.)` : ''}${job.phase === 'error' ? ` (MDS failed: ${String(job.error)}.)` : ''}`}
      controls={
        <>
          <NumberField
            label="branching factor"
            value={branching}
            onChange={(v) => set({ branching: v, depth: Math.min(values.depth, deepestFor(v)) })}
            min={2}
            max={5}
            step={1}
            integer
          />
          <NumberField
            label="depth"
            value={depth}
            onChange={(v) => set({ depth: v })}
            min={1}
            max={deepestFor(branching)}
            step={1}
            integer
          />
          <NumberField
            label="edge length $\tau$"
            value={tau}
            onChange={(v) => set({ tau: v })}
            min={TAU_RANGE[0]}
            max={TAU_RANGE[1]}
            step={0.1}
            ladder={[1, 2, 3, 5]}
          />
        </>
      }
      readouts={[
        { label: 'average distortion, disc ($d = 2$)', value: fmt(hyperbolic.average) },
        {
          label: 'average distortion, plane ($d = 2$)',
          value: fmt(sweep && planeIndex >= 0 ? sweep.average[planeIndex] : Number.NaN),
        },
        { label: 'worst-case distortion, disc', value: fmt(hyperbolic.worst) },
        {
          label: 'worst-case distortion, plane',
          value: fmt(sweep && planeIndex >= 0 ? sweep.worst[planeIndex] : Number.NaN),
        },
        {
          label: 'Euclidean $d$ that matches the disc',
          value: sweep ? (matched === undefined ? 'more than 8' : String(matched)) : '—',
        },
        { label: 'leaf gap $1 - \\|z\\|$', value: fmt(gap) },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          square
          build={buildDisc}
          overlay={
            <DraggablePoints
              points={handle}
              constrain={onSegment([Math.tanh(TAU_RANGE[0] / 2), 0], [Math.tanh(TAU_RANGE[1] / 2), 0])}
              onChange={(next) => {
                const r = next[0]?.[0]
                if (r === undefined) return
                const value = 2 * Math.atanh(Math.min(Math.max(r, 0), 0.99999))
                set({ tau: Math.round(Math.min(TAU_RANGE[1], Math.max(TAU_RANGE[0], value)) * 10) / 10 })
              }}
              colour={t.tab2}
              labels={["the root's first child: edge length τ"]}
            />
          }
        />
        <ResponsiveChart className="min-w-0" square build={buildPlane} />
      </div>
      <ResponsiveChart aspect={720 / 260} narrowAspect={1.4} build={buildCurve} />
    </FigureFrame>
  )
}
