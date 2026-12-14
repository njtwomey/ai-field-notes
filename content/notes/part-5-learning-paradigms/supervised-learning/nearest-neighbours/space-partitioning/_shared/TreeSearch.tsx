/**
 * Space-partitioning trees in the plane: how a k-d, ball or vantage-point tree partitions space (`TreeBuild`, one split
 * per step) and how an exact query searches it by branch and bound (`TreeSearch`, one node visit per step). Each figure
 * pairs the space with the tree itself, drawn as dots coloured by what the step does to each node, and explains the
 * step's decision below the space: the spreads that chose a k-d split, the leaf-size rule, the path from the root and,
 * when searching, the bound against the k-th best distance. Hovering a node outlines its region. The trees, the query
 * and its visit trace come from ./space-trees.ts (omai-engine's k-d and ball trees; the vantage-point tree and the
 * visit-by-visit search composed there, engine gap LT-6); this file only draws them, with omai-render. Shared by the
 * notes of the space-partitioning category.
 */
import { useCallback, useMemo, useState, type ReactNode } from 'react'
import { cartesian, lines, points, polygons, type Layer, type Polygon } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { tidyTree } from 'omai-render/layout'
import {
  ControlPanel,
  DraggablePoints,
  FigureFrame,
  NearestHover,
  NumberField,
  Player,
  ResponsiveChart,
  useParams,
  usePlayback,
  useTokens,
  Select,
} from 'omai-render/react'
import type { Tokens } from 'omai-render/theme'
import { generate } from 'omai-engine/data'
import { blobs, circles, moons, spirals, swissRoll } from 'omai-engine/datasets'
import { Generator, keyFromPath, type Key } from 'omai-engine/random'
import { toArray } from 'omai-engine/tensor'
import { buildSpaceTree, treeQuery, type SpaceTree, type SpaceTreeKind } from './space-trees'

export type TreeKind = 'kd' | 'ball' | 'vp'

const f3 = (v: number) => (Number.isFinite(v) ? String(Number(v.toPrecision(3))) : '—')
const RANGE: [number, number] = [-12, 12]
const FRAME = {
  x: [RANGE[0], RANGE[1], RANGE[1], RANGE[0], RANGE[0]],
  y: [RANGE[0], RANGE[0], RANGE[1], RANGE[1], RANGE[0]],
}
const KINDS = [
  { value: 'kd' as const, label: 'k-d tree' },
  { value: 'ball' as const, label: 'ball tree' },
  { value: 'vp' as const, label: 'vantage-point tree' },
]
const TREE_KIND: Record<TreeKind, SpaceTreeKind> = { kd: 'kd-tree', ball: 'ball-tree', vp: 'vp-tree' }
const SUB = ['₁', '₂']

/** Rows of a 2-D data set from a key. */
type MakeRows = (key: Key, n: number) => number[][]
const rowsOf = (x: Parameters<typeof toArray>[0]) => toArray(x) as number[][]
// The stretch of the "stretched clusters": three blobs mapped by (u, v) ↦ (0.6u − 0.4v, −0.6u + 0.8v).
const STRETCH = [
  [0.6, -0.6],
  [-0.4, 0.8],
]
const DATASETS: { value: string; label: string; make: MakeRows }[] = [
  {
    value: 'blobs',
    label: 'clusters',
    make: (key, n) => rowsOf(generate(blobs, { knobs: { n, centers: 5, boxSize: 8 }, key }).data.x),
  },
  {
    value: 'stretched',
    label: 'stretched clusters',
    make: (key, n) =>
      rowsOf(generate(blobs, { knobs: { n, centers: 3 }, key }).data.x).map(([u, v]) => [
        u * STRETCH[0][0] + v * STRETCH[1][0],
        u * STRETCH[0][1] + v * STRETCH[1][1],
      ]),
  },
  {
    value: 'uniform',
    label: 'uniform square',
    make: (key, n) => {
      const u = new Generator(key).uniform([n, 2], -1, 1).data
      return Array.from({ length: n }, (_, i) => [u[2 * i], u[2 * i + 1]])
    },
  },
  { value: 'moons', label: 'two moons', make: (key, n) => rowsOf(generate(moons, { knobs: { n }, key }).data.x) },
  {
    value: 'circles',
    label: 'nested circles',
    make: (key, n) => rowsOf(generate(circles, { knobs: { n, factor: 0.5 }, key }).data.x),
  },
  { value: 'spirals', label: 'spirals', make: (key, n) => rowsOf(generate(spirals, { knobs: { n }, key }).data.x) },
  {
    value: 'roll',
    label: 'swiss roll',
    // The roll seen end on, (t cos t, t sin t); noise 0.4 there is the old cross-section's 0.08 at its scale of 1/5.
    make: (key, n) => rowsOf(generate(swissRoll, { knobs: { n, noise: 0.4, dimension: 2 }, key }).data.x),
  },
]

/** The chosen data set, centred and scaled into the square [−10, 10]² (aspect kept), so every set fills the plot. */
function usePoints(dataset: string, n: number) {
  return useMemo(() => {
    const gen = DATASETS.find((d) => d.value === dataset) ?? DATASETS[0]
    const raw = gen.make(keyFromPath(0, `notes/space-partitioning/${dataset}`), n)
    const mid = [0, 1].map((c) => (Math.min(...raw.map((r) => r[c])) + Math.max(...raw.map((r) => r[c]))) / 2)
    const half = Math.max(...raw.flatMap((r) => [Math.abs(r[0] - mid[0]), Math.abs(r[1] - mid[1])])) || 1
    const rows = raw.map((r) => [((r[0] - mid[0]) / half) * 10, ((r[1] - mid[1]) / half) * 10])
    return {
      rows,
      xs: rows.map((r) => r[0]),
      ys: rows.map((r) => r[1]),
    }
  }, [dataset, n])
}

type Poly = { x: number[]; y: number[] }
type Cell = { lo: number[]; hi: number[] }

const circle = (cx: number, cy: number, r: number, steps = 64): Poly => {
  const x: number[] = []
  const y: number[] = []
  for (let i = 0; i <= steps; i++) {
    x.push(cx + r * Math.cos((2 * Math.PI * i) / steps))
    y.push(cy + r * Math.sin((2 * Math.PI * i) / steps))
  }
  return { x, y }
}

const rect = (lo: readonly number[], hi: readonly number[]): Poly => ({
  x: [lo[0], hi[0], hi[0], lo[0], lo[0]],
  y: [lo[1], lo[1], hi[1], hi[1], lo[1]],
})

/** NaN-separated polyline of several outlines, so one layer draws them all. */
const joined = (parts: Poly[]): Poly => ({
  x: parts.flatMap((p) => [...p.x, NaN]),
  y: parts.flatMap((p) => [...p.y, NaN]),
})

/** A filled region (the first closed outline of a polyline), as a polygon without edges. */
const fill = (p: Poly, colour: string, opacity: number): Polygon => {
  const end = p.x.findIndex((v) => Number.isNaN(v))
  const k = end < 0 ? p.x.length : end
  return { points: p.x.slice(0, k).map((x, i): [number, number] => [x, p.y[i]]), colour, opacity, edges: false }
}

type Segment = { from: readonly [number, number]; to: readonly [number, number] }
/** Line segments as one NaN-broken polyline. */
const segmentLine = (segments: readonly Segment[]): Poly => ({
  x: segments.flatMap((s) => [s.from[0], s.to[0], NaN]),
  y: segments.flatMap((s) => [s.from[1], s.to[1], NaN]),
})

/**
 * The region each k-d node owns: the plot's square cut by the splits on the path from the root (the cells tile the
 * plane, unlike the tight box of a node's points, which the search's bound uses).
 */
function kdCells(tree: SpaceTree): Cell[] {
  const cells: Cell[] = []
  const walk = (id: number, lo: number[], hi: number[]) => {
    cells[id] = { lo, hi }
    const nd = tree.nodes[id]
    if (nd.left < 0) return
    const j = nd.dim
    walk(
      nd.left,
      lo,
      hi.map((v, c) => (c === j ? nd.split : v)),
    )
    walk(
      nd.right,
      lo.map((v, c) => (c === j ? nd.split : v)),
      hi,
    )
  }
  if (tree.nodes.length) walk(0, [RANGE[0], RANGE[0]], [RANGE[1], RANGE[1]])
  return cells
}

/** Internal nodes in breadth-first order: the order in which the build figure applies the splits. */
function splitOrder(tree: SpaceTree): number[] {
  const out: number[] = []
  const queue = tree.nodes.length ? [0] : []
  while (queue.length) {
    const id = queue.shift()!
    const nd = tree.nodes[id]
    if (nd.left < 0) continue
    out.push(id)
    queue.push(nd.left, nd.right)
  }
  return out
}

/** The point indices of a node. */
const pointsOf = (tree: SpaceTree, id: number) => tree.nodes[id].points

/** The range of each coordinate over a node's points. */
const spreadOf = (tree: SpaceTree, id: number) =>
  [0, 1].map((c) => {
    const v = pointsOf(tree, id).map((i) => tree.data[i * 2 + c])
    return { lo: Math.min(...v), hi: Math.max(...v) }
  })

/** The outline the search's bound is computed from: the tight box (k-d), the ball, or the shell (vantage point). */
function boundOutline(tree: SpaceTree, id: number): Poly {
  const nd = tree.nodes[id]
  if (tree.kind === 'kd-tree') return rect(nd.lower!, nd.upper!)
  if (tree.kind === 'ball-tree') return circle(nd.centre![0], nd.centre![1], nd.radius!)
  if (!nd.anchor || !nd.shell) return FRAME
  const [cx, cy] = nd.anchor
  return joined([circle(cx, cy, nd.shell[0]), circle(cx, cy, nd.shell[1])])
}

/** A node's region for hovering: its k-d cell, else the outline its bound uses. */
const regionOf = (tree: SpaceTree, cells: Cell[], id: number) =>
  tree.kind === 'kd-tree' ? rect(cells[id].lo, cells[id].hi) : boundOutline(tree, id)

/** One line about a node, for the hover readout. */
function describe(tree: SpaceTree, id: number): string {
  const nd = tree.nodes[id]
  const n = nd.points.length
  if (nd.left < 0) return `leaf, ${n} points`
  if (tree.kind === 'kd-tree') return `split x${SUB[nd.dim]} at ${f3(nd.split)}, ${n} points`
  if (tree.kind === 'ball-tree') return `ball of radius ${f3(nd.radius!)}, ${n} points`
  return `vantage point ${nd.vantage}, μ = ${f3(nd.split)}, ${n} points`
}

/** The test on the edge from a node to its child, as the path from the root reads it. */
function edgeTest(tree: SpaceTree, parent: number, child: number): string {
  const nd = tree.nodes[parent]
  const left = child === nd.left
  if (tree.kind === 'kd-tree') return `x${SUB[nd.dim]} ${left ? '<' : '≥'} ${f3(nd.split)}`
  if (tree.kind === 'ball-tree') return left ? 'first half' : 'second half'
  return `${left ? 'inside' : 'outside'} μ = ${f3(nd.split)} of point ${nd.vantage}`
}

/** How a step treats a node of the tree: its colour (palette slot 0 or 1, ink or neutral) and whether it is current. */
type Tone = 0 | 1 | 'ink' | 'neutral'
type NodeState = 'active' | 'done' | 'idle'

/** The tree drawn as dots on a tidy layout: parents over children, coloured by tone, with the highlighted path in ink. */
function TreeChart({
  parents,
  tone,
  state,
  ringed,
  highlight,
  onHover,
  label,
}: {
  parents: (number | null)[]
  tone: Tone[]
  state: NodeState[]
  /** Nodes drawn as rings (pruned nodes), by id. */
  ringed?: Set<number>
  highlight: number[]
  onHover: (id: number | null) => void
  label: string
}) {
  const t = useTokens()
  const xy = useMemo(() => {
    const nodes = parents.map((_, id) => ({ id: String(id), width: 8, height: 8 }))
    const edges = parents.flatMap((p, id) => (p === null ? [] : [{ from: String(p), to: String(id) }]))
    const l = tidyTree({ nodes, edges }, { levelSep: 30, siblingSep: 4, margin: 4 })
    return parents.map((_, id): [number, number] => {
      const b = l.nodes[String(id)]
      return b ? [b.x, -b.y] : [Number.NaN, Number.NaN]
    })
  }, [parents])

  const build = useCallback(
    (fig: Figure) => {
      const colour = (k: Tone) => (k === 0 ? t.tab0 : k === 1 ? t.tab1 : k === 'ink' ? t.fg : t.muted)
      const onPath = new Set(highlight)
      const edge = (hot: boolean) =>
        parents.flatMap((p, id) =>
          (p !== null && onPath.has(p) && onPath.has(id)) === hot && p !== null ? [{ from: xy[p], to: xy[id] }] : [],
        )
      const faint = segmentLine(edge(false))
      const hot = segmentLine(edge(true))
      const layers: Layer[] = [
        lines([
          { x: faint.x, y: faint.y, colour: t.muted, width: 1, opacity: 0.6 },
          ...(hot.x.length ? [{ x: hot.x, y: hot.y, colour: t.fg, width: 2 }] : []),
        ]),
      ]
      // The node of this step gets an ink disc beneath its dot, which reads as a ring.
      const active = state.flatMap((s, id) => (s === 'active' ? [id] : []))
      if (active.length)
        layers.push(
          points([{ x: active.map((i) => xy[i][0]), y: active.map((i) => xy[i][1]), colour: t.fg, size: 15 }]),
        )
      const sets = (['neutral', 'ink', 0, 1] as Tone[]).flatMap((k) =>
        (['idle', 'done', 'active'] as NodeState[]).flatMap((s) => {
          const ids = tone.flatMap((v, id) => (v === k && state[id] === s && Number.isFinite(xy[id][0]) ? [id] : []))
          return ids.length
            ? [
                {
                  x: ids.map((i) => xy[i][0]),
                  y: ids.map((i) => xy[i][1]),
                  colour: colour(k),
                  size: 8,
                  opacity: s === 'idle' ? 0.25 : 1,
                },
              ]
            : []
        }),
      )
      if (sets.length) layers.push(points(sets))
      // Pruned nodes as rings: a page-coloured centre over the dot.
      const rings = ringed ? [...ringed] : []
      if (rings.length)
        layers.push(
          points([
            { x: rings.map((i) => xy[i][0]), y: rings.map((i) => xy[i][1]), colour: t.bg, size: 4, outline: false },
          ]),
        )
      const xs = xy.map((p) => p[0]).filter(Number.isFinite)
      const ys = xy.map((p) => p[1]).filter(Number.isFinite)
      const pad = (lo: number, hi: number): [number, number] => {
        const m = Math.max(hi - lo, 1) * 0.04 + 6
        return [lo - m, hi + m]
      }
      return cartesian(layers, {
        figure: fig,
        legend: false,
        tooltip: false,
        x: { show: false, splitLine: false, limits: pad(Math.min(...xs), Math.max(...xs)) },
        y: { show: false, splitLine: false, limits: pad(Math.min(...ys), Math.max(...ys)) },
      })
    },
    [parents, xy, tone, state, ringed, highlight, t],
  )

  return (
    <div role="img" aria-label={label}>
      <ResponsiveChart
        aspect={1.1}
        build={build}
        overlay={<NearestHover points={xy} onHover={(i) => onHover(i < 0 ? null : i)} />}
      />
    </div>
  )
}

/** Each node's parent (children in creation order: left, then right). */
function useParents(tree: SpaceTree) {
  return useMemo(() => {
    const parents: (number | null)[] = tree.nodes.map(() => null)
    tree.nodes.forEach((nd, id) => {
      if (nd.left >= 0) {
        parents[nd.left] = id
        parents[nd.right] = id
      }
    })
    return parents
  }, [tree])
}

/** Root first. */
const pathTo = (parents: (number | null)[], id: number) => {
  const out: number[] = []
  for (let v: number | null = id; v !== null; v = parents[v]) out.unshift(v)
  return out
}

/** The path from the root to a node as its chain of tests. */
function PathLine({ tree, parents, id }: { tree: SpaceTree; parents: (number | null)[]; id: number }) {
  const path = pathTo(parents, id)
  const tests = path.slice(1).map((c, i) => edgeTest(tree, path[i], c))
  return (
    <div>
      <span className="text-muted-foreground">path: </span>
      {tests.length ? `root → ${tests.join(' → ')}` : 'the root'}
      <span className="text-muted-foreground"> (depth {path.length - 1})</span>
    </div>
  )
}

const DATA_OPTIONS = DATASETS.map(({ value, label }) => ({ value, label }))

/** The data and tree knobs both figures share, with the tree the note opens with. */
const treeDefaults = (index: TreeKind) => ({ dataset: 'blobs' as string, n: 240, kind: index as TreeKind, leafSize: 6 })
type TreeParams = ReturnType<typeof treeDefaults>

/** The "1 · data and tree" group of controls. */
function TreeControls({ values, set }: { values: TreeParams; set: (patch: Partial<TreeParams>) => void }) {
  return (
    <ControlPanel title="1 · data and tree" columns={4}>
      <Select label="data" value={values.dataset} options={DATA_OPTIONS} onChange={(v) => set({ dataset: v })} />
      <NumberField
        label="points"
        value={values.n}
        onChange={(v) => set({ n: v })}
        min={20}
        max={3000}
        step={1}
        integer
        ladder={[120, 240, 1000]}
      />
      <Select label="index" value={values.kind} options={KINDS} onChange={(v) => set({ kind: v })} />
      <NumberField
        label="leaf size"
        value={values.leafSize}
        onChange={(v) => set({ leafSize: v })}
        min={1}
        max={100}
        step={1}
        integer
        ladder={[2, 6, 16, 40]}
      />
    </ControlPanel>
  )
}

function useTree(dataset: string, kind: TreeKind, leafSize: number, n: number) {
  const pts = usePoints(dataset, n)
  const tree = useMemo(() => buildSpaceTree(TREE_KIND[kind], pts.rows, leafSize), [pts, kind, leafSize])
  const cells = useMemo(() => (tree.kind === 'kd-tree' ? kdCells(tree) : []), [tree])
  return { pts, tree, cells }
}

/** The hovered node's region over the plot: a light fill and a bold outline. */
const hoverLayers = (region: Poly | null, t: Tokens): Layer[] =>
  region ? [polygons([fill(region, t.fg, 0.06)]), lines([{ x: region.x, y: region.y, colour: t.fg, width: 2.5 }])] : []

/** The plotting options of the space: the square [−12, 12]², equal units, no legend. */
const spaceOptions = (fig: Figure) => ({
  figure: fig,
  aspect: 'equal' as const,
  legend: false,
  x: { label: '$x_1$', limits: RANGE },
  y: { label: '$x_2$', limits: RANGE },
})

/**
 * The space and the tree: side by side when the figure is wide enough (a container query, so it follows the figure's
 * width, not the window's), stacked in a narrow note column.
 */
function SpaceAndTree({ space, footer, tree }: { space: ReactNode; footer: ReactNode; tree: ReactNode }) {
  return (
    <div className="@container">
      <div className="grid grid-cols-1 gap-4 @3xl:grid-cols-[minmax(0,1.15fr)_minmax(0,1fr)]">
        <div className="flex min-w-0 flex-col gap-2">
          <div className="text-xs font-medium text-muted-foreground">space</div>
          <div className="w-full">{space}</div>
          <div className="text-xs">{footer}</div>
        </div>
        <div className="flex min-w-0 flex-col gap-2">
          <div className="text-xs font-medium text-muted-foreground">tree</div>
          <div>{tree}</div>
        </div>
      </div>
    </div>
  )
}

const Footer = ({ children }: { children: ReactNode }) => (
  <div className="flex flex-col gap-0.5 leading-snug">{children}</div>
)

/** Why the build made this split: the spreads (k-d and ball), the vantage point (vp), and the leaf-size rule. */
function BuildDecision({
  tree,
  parents,
  id,
  leafSize,
}: {
  tree: SpaceTree
  parents: (number | null)[]
  id: number
  leafSize: number
}) {
  if (id < 0)
    return (
      <Footer>
        <div>
          The root holds all {tree.n} points. A node is split while it holds more than the leaf size, {leafSize} points;
          play to apply the splits.
        </div>
      </Footer>
    )
  const nd = tree.nodes[id]
  const n = nd.points.length
  const nl = tree.nodes[nd.left].points.length
  const nr = n - nl
  const leafNote = (m: number) => (m <= leafSize ? 'a leaf' : 'split again later')
  let why: ReactNode
  if (tree.kind === 'vp-tree') {
    why = (
      <div>
        Vantage point: point {nd.vantage}, the node&apos;s point farthest from its centroid. The node&apos;s points are
        sorted by distance from it and split at the median, μ = {f3(nd.split)}.
      </div>
    )
  } else {
    const s = spreadOf(tree, id)
    const w = s.map((r) => r.hi - r.lo)
    const j = w[1] > w[0] ? 1 : 0
    why = (
      <div>
        Spread of the node&apos;s points: x₁ over [{f3(s[0].lo)}, {f3(s[0].hi)}] (width {f3(w[0])}), x₂ over [
        {f3(s[1].lo)}, {f3(s[1].hi)}] (width {f3(w[1])}). The wider coordinate, x{SUB[j]}, is split at its median,{' '}
        {f3(nd.split)}
        {tree.kind === 'ball-tree'
          ? `, and each half gets the smallest ball around its centroid that covers it (radii ${f3(tree.nodes[nd.left].radius!)} and ${f3(tree.nodes[nd.right].radius!)})`
          : ''}
        .
      </div>
    )
  }
  return (
    <Footer>
      <PathLine tree={tree} parents={parents} id={id} />
      {why}
      <div>
        Children: {nl} points ({leafNote(nl)}) and {nr} points ({leafNote(nr)}); a node with at most {leafSize} points
        is a leaf.
      </div>
    </Footer>
  )
}

// ── Building: how the space is partitioned ───────────────────────────────────────────────────────────────────────────

/** The construction, one split per step: the region being split, the split, and which child each point goes to. */
export function TreeBuild({ index = 'kd' }: { index?: TreeKind }) {
  const t = useTokens()
  const { values, set } = useParams(treeDefaults(index))
  const { dataset, kind, leafSize, n } = values
  const { pts, tree, cells } = useTree(dataset, kind, leafSize, n)
  const parents = useParents(tree)
  const order = useMemo(() => splitOrder(tree), [tree])
  const pb = usePlayback(order.length + 1, { fps: 60 })
  const [hover, setHover] = useState<number | null>(null)
  const at = Math.min(pb.frame, order.length)
  const done = useMemo(() => order.slice(0, at), [order, at])
  const currentId = at > 0 ? order[at - 1] : -1
  const current = currentId >= 0 ? tree.nodes[currentId] : null

  const view = useMemo(() => {
    const applied = new Set(done)
    let splits: Segment[] = []
    let outlines: Poly[] = []
    let currentSplit: Poly | null = null
    let region: Poly | null = null
    if (tree.kind === 'kd-tree') {
      splits = done.map((id) => {
        const nd = tree.nodes[id]
        const { lo, hi } = cells[id]
        return nd.dim === 0
          ? { from: [nd.split, lo[1]] as const, to: [nd.split, hi[1]] as const }
          : { from: [lo[0], nd.split] as const, to: [hi[0], nd.split] as const }
      })
    } else if (tree.kind === 'ball-tree') {
      // The balls of the current leaves: children of applied splits that have not been split themselves.
      outlines = done
        .flatMap((id) => [tree.nodes[id].left, tree.nodes[id].right])
        .filter((c) => !applied.has(c))
        .map((c) => boundOutline(tree, c))
    } else {
      outlines = done.map((id) => {
        const nd = tree.nodes[id]
        return circle(tree.data[nd.vantage! * 2], tree.data[nd.vantage! * 2 + 1], nd.split)
      })
    }
    if (current) {
      region = tree.kind === 'vp-tree' ? null : regionOf(tree, cells, currentId)
      if (tree.kind === 'kd-tree') {
        const { lo, hi } = cells[currentId]
        currentSplit =
          current.dim === 0
            ? { x: [current.split, current.split], y: [lo[1], hi[1]] }
            : { x: [lo[0], hi[0]], y: [current.split, current.split] }
      } else if (tree.kind === 'ball-tree') {
        currentSplit = joined([boundOutline(tree, current.left), boundOutline(tree, current.right)])
      } else {
        const v = current.vantage!
        currentSplit = circle(tree.data[v * 2], tree.data[v * 2 + 1], current.split)
      }
    }
    // The tree: nodes appear when their parent is split; the split node is active, its children take the points'
    // colours, nodes already split are ink and nodes still to split neutral.
    const visible = tree.nodes.map((_, id) => id === 0 || applied.has(parents[id]!))
    const tone: Tone[] = tree.nodes.map((_, id) =>
      current && id === current.left ? 0 : current && id === current.right ? 1 : applied.has(id) ? 'ink' : 'neutral',
    )
    const nodeState: NodeState[] = tree.nodes.map((_, id) =>
      id === currentId ? 'active' : visible[id] ? 'done' : 'idle',
    )
    return {
      splits: segmentLine(splits),
      outlines: joined(outlines),
      currentSplit,
      region,
      visible,
      tone,
      nodeState,
      leftPts: current ? pointsOf(tree, current.left) : [],
      rightPts: current ? pointsOf(tree, current.right) : [],
    }
  }, [tree, done, cells, current, currentId, parents])

  const hovered = hover !== null && view.visible[hover] ? hover : null
  const vantage = kind === 'vp' && current ? current.vantage! : -1

  const buildSpace = useCallback(
    (fig: Figure) => {
      const layers: Layer[] = []
      if (view.region) layers.push(polygons([fill(view.region, t.tab0, 0.1)]))
      layers.push(
        lines([
          { x: FRAME.x, y: FRAME.y, colour: t.muted, width: 1 },
          { x: view.splits.x, y: view.splits.y, colour: t.fg, width: 1 },
          { x: view.outlines.x, y: view.outlines.y, colour: t.muted, width: 1 },
        ]),
      )
      const children = [
        { ids: view.leftPts, colour: t.tab0 },
        { ids: view.rightPts, colour: t.tab1 },
      ].filter((c) => c.ids.length)
      layers.push(
        points([
          { x: pts.xs, y: pts.ys, colour: t.muted, size: 4 },
          ...children.map((c) => ({
            x: c.ids.map((i) => pts.xs[i]),
            y: c.ids.map((i) => pts.ys[i]),
            colour: c.colour,
            size: 6,
          })),
        ]),
      )
      if (view.currentSplit)
        layers.push(lines([{ x: view.currentSplit.x, y: view.currentSplit.y, colour: t.fg, width: 2 }]))
      if (vantage >= 0)
        layers.push(
          points([
            { x: [tree.data[vantage * 2]], y: [tree.data[vantage * 2 + 1]], colour: t.fg, symbol: 'diamond', size: 13 },
          ]),
        )
      layers.push(...hoverLayers(hovered !== null ? regionOf(tree, cells, hovered) : null, t))
      return cartesian(layers, spaceOptions(fig))
    },
    [view, pts, vantage, tree, cells, hovered, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Building the tree: how the space is partitioned"
      playback={pb}
      controls={
        <div className="flex w-full flex-col gap-3">
          <TreeControls values={values} set={set} />
          <ControlPanel title="2 · splits">
            <div className="w-full" aria-label="split">
              <Player controller={pb} stamp={(p) => (p === 0 ? 'the root' : `${p} of ${order.length}`)} />
            </div>
          </ControlPanel>
        </div>
      }
      readouts={[
        { label: 'regions', value: `${1 + at} of ${order.length + 1}` },
        { label: 'depth', value: current ? current.depth : 0 },
        { label: 'hovered node', value: hovered !== null ? `${hovered}: ${describe(tree, hovered)}` : '—' },
      ]}
      caption={
        <>
          The space and its tree, one dot per node. Each step splits one node, breadth first: the node is ringed in the
          tree with its path from the root, its region is shaded blue in the space, and its two children (and the points
          sent to each) are blue and orange. The finished tree is drawn faintly from the start, and nodes darken as
          their parent is split. Below the space: why this split was made.{' '}
          {kind === 'kd'
            ? 'The k-d regions tile the plane: every point of space lies in exactly one leaf.'
            : kind === 'ball'
              ? 'Ball-tree balls may overlap and cover only the data, not all of space.'
              : 'A vantage-point child is its parent’s region inside or outside the circle.'}{' '}
          Hover a node of the tree to outline its region.
        </>
      }
    >
      <SpaceAndTree
        space={<ResponsiveChart square build={buildSpace} />}
        footer={<BuildDecision tree={tree} parents={parents} id={currentId} leafSize={leafSize} />}
        tree={
          <TreeChart
            parents={parents}
            label={`${KINDS.find((k) => k.value === kind)!.label} under construction`}
            tone={view.tone}
            state={view.nodeState}
            highlight={currentId >= 0 ? pathTo(parents, currentId) : []}
            onHover={setHover}
          />
        }
      />
    </FigureFrame>
  )
}

// ── Searching: one query by branch and bound ─────────────────────────────────────────────────────────────────────────

/** An exact k-NN query by branch and bound, one node visit per step; `index` picks the tree it opens with. */
export function TreeSearch({ index = 'kd' }: { index?: TreeKind }) {
  const t = useTokens()
  const { values, set } = useParams({ ...treeDefaults(index), k: 5 })
  const { dataset, kind, leafSize, n, k } = values
  const { pts, tree, cells } = useTree(dataset, kind, leafSize, n)
  const parents = useParents(tree)
  const [query, setQuery] = useState<[number, number]>([1.5, -0.5])
  const [hover, setHover] = useState<number | null>(null)
  const kk = Math.min(k, n)
  const result = useMemo(() => treeQuery(tree, query, kk), [tree, query, kk])
  const events = result.visits
  const pb = usePlayback(events.length + 1, { fps: 60 })
  const at = Math.min(pb.frame, events.length)
  const seen = useMemo(() => events.slice(0, at), [events, at])
  const current = at > 0 ? events[at - 1] : null

  // The whole partition, faint: k-d splits across their cells, ball-tree leaf balls, vantage-point circles.
  const partition = useMemo(() => {
    if (tree.kind === 'kd-tree')
      return {
        lines: segmentLine(
          tree.nodes.flatMap((nd, id) => {
            if (nd.left < 0) return []
            const { lo, hi } = cells[id]
            return [
              nd.dim === 0
                ? { from: [nd.split, lo[1]] as const, to: [nd.split, hi[1]] as const }
                : { from: [lo[0], nd.split] as const, to: [hi[0], nd.split] as const },
            ]
          }),
        ),
        curves: joined([]),
      }
    const parts = tree.nodes.flatMap((nd, id) => {
      if (tree.kind === 'ball-tree') return nd.left < 0 ? [boundOutline(tree, id)] : []
      return nd.left < 0 ? [] : [circle(tree.data[nd.vantage! * 2], tree.data[nd.vantage! * 2 + 1], nd.split)]
    })
    return { lines: segmentLine([]), curves: joined(parts) }
  }, [tree, cells])

  const drawn = useMemo(() => {
    const scanIds = seen.filter((v) => v.action === 'scan').map((v) => v.node)
    const pruneIds = seen.filter((v) => v.action === 'prune').map((v) => v.node)
    const region = (id: number) => regionOf(tree, cells, id)
    // The tree: unvisited nodes dimmed; descended ink, scanned leaves colour 1, pruned nodes colour 2 (as rings); the
    // node of this step active, and the path from the root to it highlighted.
    const action = new Map<number, string>()
    for (const v of seen) action.set(v.node, v.action)
    const tone: Tone[] = tree.nodes.map((_, id) => {
      const a = action.get(id)
      return a === 'scan' ? 0 : a === 'prune' ? 1 : a === 'descend' ? 'ink' : 'neutral'
    })
    const nodeState: NodeState[] = tree.nodes.map((_, id) =>
      current && id === current.node ? 'active' : action.has(id) ? 'done' : 'idle',
    )
    return {
      scanIds,
      scanned: joined(scanIds.map(region)),
      pruned: joined(pruneIds.map(region)),
      points: scanIds.flatMap((id) => pointsOf(tree, id)),
      pruneCount: pruneIds.length,
      prunedSet: new Set(pruneIds),
      tone,
      nodeState,
    }
  }, [seen, tree, cells, current])
  const worst = current ? current.worst : Infinity
  const before = at > 1 ? events[at - 2].worst : Infinity
  const done = at === events.length
  const answer = done ? result.indices : []
  const radius = Number.isFinite(worst) ? circle(query[0], query[1], worst) : null
  const cur = current ? boundOutline(tree, current.node) : null
  const boundName = kind === 'kd' ? 'box of its points' : kind === 'ball' ? 'ball' : 'shell'
  const hoveredVisit = hover !== null ? seen.filter((v) => v.node === hover).at(-1) : undefined

  const buildSpace = useCallback(
    (fig: Figure) => {
      const layers: Layer[] = []
      if (tree.kind === 'kd-tree' && drawn.scanIds.length)
        layers.push(polygons(drawn.scanIds.map((id) => fill(regionOf(tree, cells, id), t.tab0, 0.12))))
      layers.push(
        lines([
          { x: FRAME.x, y: FRAME.y, colour: t.muted, width: 1 },
          { x: partition.lines.x, y: partition.lines.y, colour: t.muted, width: 1 },
          { x: partition.curves.x, y: partition.curves.y, colour: t.muted, width: 1 },
        ]),
        points([{ x: pts.xs, y: pts.ys, colour: t.muted, size: 4 }]),
        lines([
          { x: drawn.scanned.x, y: drawn.scanned.y, colour: t.tab0, width: 1.5 },
          { x: drawn.pruned.x, y: drawn.pruned.y, colour: t.tab1, width: 1, dash: 'dashed' },
        ]),
      )
      if (drawn.points.length)
        layers.push(
          points([
            { x: drawn.points.map((i) => pts.xs[i]), y: drawn.points.map((i) => pts.ys[i]), colour: t.tab0, size: 6 },
          ]),
        )
      const ink = [
        ...(cur ? [{ x: cur.x, y: cur.y, colour: t.fg, width: 2 }] : []),
        ...(radius ? [{ x: radius.x, y: radius.y, colour: t.fg, width: 1, dash: 'dashed' as const }] : []),
        ...(answer.length
          ? [
              {
                ...segmentLine(answer.map((i) => ({ from: query, to: [pts.xs[i], pts.ys[i]] as const }))),
                colour: t.fg,
                width: 1.5,
              },
            ]
          : []),
      ]
      if (ink.length) layers.push(lines(ink))
      layers.push(...hoverLayers(hover !== null ? regionOf(tree, cells, hover) : null, t))
      return cartesian(layers, spaceOptions(fig))
    },
    [tree, cells, drawn, partition, pts, cur, radius, answer, query, hover, t],
  )

  const decision = !current ? (
    <Footer>
      <div>
        The search starts at the root with no candidates, so the k-th best distance r is ∞. Each node is first bounded:
        the distance from the query to the node&apos;s {boundName} is no more than the distance to any of its points.
      </div>
    </Footer>
  ) : (
    <Footer>
      <PathLine tree={tree} parents={parents} id={current.node} />
      <div>
        Node {current.node}: bound {f3(current.bound)} against r = {f3(before)} before this visit.{' '}
        {current.action === 'prune'
          ? `The bound exceeds r, so no point of the node can enter the ${kk} best: the node and its whole subtree are skipped.`
          : current.action === 'scan'
            ? `The bound is below r and the node is a leaf (at most ${leafSize} points): its ${tree.nodes[current.node].points.length} distances are computed, and r becomes ${f3(current.worst)}.`
            : 'The bound is below r, so the search descends: both children are bounded and the nearer one is visited first.'}
      </div>
      {done && <div>Search complete: the {kk} answers are joined to the query.</div>}
    </Footer>
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Searching the tree: exact $k$-NN by branch and bound"
      playback={pb}
      controls={
        <div className="flex w-full flex-col gap-3">
          <TreeControls values={values} set={set} />
          <ControlPanel title="2 · search">
            <NumberField
              label="$k$"
              value={k}
              onChange={(v) => set({ k: v })}
              min={1}
              max={50}
              step={1}
              integer
              ladder={[1, 5, 10]}
            />
          </ControlPanel>
          <ControlPanel title="3 · visits">
            <div className="w-full" aria-label="visit">
              <Player controller={pb} stamp={(p) => (p === 0 ? 'start' : `${p}: ${events[p - 1]?.action ?? ''}`)} />
            </div>
          </ControlPanel>
        </div>
      }
      readouts={[
        { label: 'k-th best distance', value: f3(worst) },
        {
          label: 'distances in total',
          value: `${result.distanceEvaluations} of ${n} (${f3((100 * result.distanceEvaluations) / n)}%)`,
        },
        { label: 'nodes pruned', value: drawn.pruneCount },
        {
          label: 'hovered node',
          value:
            hover !== null
              ? `${hover}: ${describe(tree, hover)}${hoveredVisit ? `; ${hoveredVisit.action}, bound ${f3(hoveredVisit.bound)}` : '; not visited yet'}`
              : '—',
        },
      ]}
      caption={
        <>
          The space and its tree. Each step visits one node, nearer child first, along the ringed node&apos;s path from
          the root. A scanned leaf (blue{kind === 'kd' ? ', its region shaded' : ''}) adds its points to the candidates,
          and the dashed ink circle around the query is the k-th best distance so far. A node is pruned (orange, dashed)
          when its lower bound, the distance from the query to the node&apos;s {boundName} (bold ink), already exceeds
          that circle; its whole subtree is skipped and stays faint in the tree. Below the space: the reason for this
          step. Drag the query; hover a node of the tree to outline its region.
        </>
      }
    >
      <SpaceAndTree
        space={
          <ResponsiveChart
            square
            build={buildSpace}
            overlay={
              <DraggablePoints
                points={[query]}
                colour={t.tab2}
                labels={['query']}
                onChange={(moved) => {
                  const q = moved[0]
                  if (q) setQuery([q[0], q[1]])
                }}
              />
            }
          />
        }
        footer={decision}
        tree={
          <TreeChart
            parents={parents}
            label={`${KINDS.find((x) => x.value === kind)!.label} being searched`}
            tone={drawn.tone}
            state={drawn.nodeState}
            ringed={drawn.prunedSet}
            highlight={current ? pathTo(parents, current.node) : []}
            onHover={setHover}
          />
        }
      />
    </FigureFrame>
  )
}
