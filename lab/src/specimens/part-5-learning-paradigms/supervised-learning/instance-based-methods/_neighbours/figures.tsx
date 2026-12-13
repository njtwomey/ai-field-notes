/**
 * Nearest-neighbour search in two dimensions with a draggable query, on omai-engine's spatial indexes
 * (`omai-engine/numerics/spatial`): the k-d and ball trees' branch and bound (replayed from the query log), the buckets of
 * locality-sensitive hashing, HNSW's layered descent, and a recall-against-speed study composed from the same indexes.
 */
import { useCallback, useMemo, useRef, useState } from 'react'
import { generate } from 'omai-engine/data'
import { blobs } from 'omai-engine/datasets'
import { cdist } from 'omai-engine/numerics/geometry'
import {
  ballTree,
  hnswIndex,
  ivfIndex,
  kdTree,
  kNearest,
  lshIndex,
  productQuantiser,
  pStableHash,
  randomHyperplanes,
  type HashFamily,
  type SpatialTree,
} from 'omai-engine/numerics/spatial'
import { foldIn, keyFromPath } from 'omai-engine/random'
import { toArray, toFlat } from 'omai-engine/tensor'
import { cartesian, contours, lines, points, type Layer } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  useJob,
  usePlayback,
  useParams,
  useTokens,
  Choice,
  Select,
} from 'omai-render/react'
import { slot } from '@lab/kit/plot/data'
import { formatValue } from '@lab/views/format'

const f3 = (v: number) => (Number.isFinite(v) ? formatValue(Number(v.toPrecision(3))) : '—')
const RANGE: [number, number] = [-12, 12]
type P2 = [number, number]
type Outline = { x: number[]; y: number[] }

/** Clustered points in the plane (omai blobs: five clusters in a box of half-width 8): the data of every 2-D figure. */
function usePoints(n: number, seed: number) {
  return useMemo(() => {
    const g = generate(blobs, { knobs: { n, centers: 5, boxSize: 8 }, key: keyFromPath(0, 'lab-neighbours', seed) })
    const rows = toArray(g.data.x as Parameters<typeof toArray>[0]) as number[][]
    return { rows, xs: rows.map((r) => r[0] ?? 0), ys: rows.map((r) => r[1] ?? 0) }
  }, [n, seed])
}

const circle = (cx: number, cy: number, r: number, steps = 48): Outline => {
  const x: number[] = []
  const y: number[] = []
  for (let i = 0; i <= steps; i++) {
    x.push(cx + r * Math.cos((2 * Math.PI * i) / steps))
    y.push(cy + r * Math.sin((2 * Math.PI * i) / steps))
  }
  return { x, y }
}

const box = (lo: readonly number[], hi: readonly number[]): Outline => ({
  x: [lo[0] ?? 0, hi[0] ?? 0, hi[0] ?? 0, lo[0] ?? 0, lo[0] ?? 0],
  y: [lo[1] ?? 0, lo[1] ?? 0, hi[1] ?? 0, hi[1] ?? 0, lo[1] ?? 0],
})

/** A node's outline: its bounding box (k-d) or its ball. */
const outline = (tree: SpatialTree, id: number): Outline => {
  const b = tree.nodes[id]?.bounds
  if (!b) return { x: [], y: [] }
  return tree.kind === 'kd'
    ? box(b.lo ?? [0, 0], b.hi ?? [0, 0])
    : circle(b.centre?.[0] ?? 0, b.centre?.[1] ?? 0, b.radius)
}

/** A node's lower bound on the distance from q to its points: to the box (k-d), or to the ball. */
const nodeBound = (tree: SpatialTree, id: number, q: P2): number => {
  const b = tree.nodes[id]?.bounds
  if (!b) return 0
  if (tree.kind === 'kd') {
    const gap = (v: number, lo: number, hi: number) => (v < lo ? lo - v : v > hi ? v - hi : 0)
    return Math.hypot(gap(q[0], b.lo?.[0] ?? 0, b.hi?.[0] ?? 0), gap(q[1], b.lo?.[1] ?? 0, b.hi?.[1] ?? 0))
  }
  return Math.max(0, Math.hypot(q[0] - (b.centre?.[0] ?? 0), q[1] - (b.centre?.[1] ?? 0)) - b.radius)
}

/** NaN-separated polyline of several outlines, so one series draws them all. */
const joined = (parts: Outline[]): Outline => ({
  x: parts.flatMap((p) => [...p.x, Number.NaN]),
  y: parts.flatMap((p) => [...p.y, Number.NaN]),
})

const pointsOf = (pts: { xs: number[]; ys: number[] }, ids: readonly number[]) => ({
  x: ids.map((i) => pts.xs[i] ?? 0),
  y: ids.map((i) => pts.ys[i] ?? 0),
})

/** The query handle, as an overlay. */
function QueryHandle({ query, onChange, colour }: { query: P2; onChange: (q: P2) => void; colour: string }) {
  return (
    <DraggablePoints
      points={[query]}
      colour={colour}
      labels={['query']}
      onChange={([p]) =>
        p && onChange([Math.min(RANGE[1], Math.max(RANGE[0], p[0])), Math.min(RANGE[1], Math.max(RANGE[0], p[1]))])
      }
    />
  )
}

// ── Trees ────────────────────────────────────────────────────────────────────────────────────────────────────────────

type TreeEvent = { action: 'scan' | 'prune'; node: number; bound: number; worst: number; scanned: number }

/**
 * The search as a sequence of leaf scans and prunes, replayed from the query log: the search is depth first, entering
 * the children of a node nearer bound first, so walking the tree in that order and reading each child as visited or
 * pruned from the log gives the order of events. The k-th best distance after each scan comes from the leaf's points.
 */
function treeEvents(tree: SpatialTree, query: P2, k: number, dist: readonly number[]): TreeEvent[] {
  const log = tree.query([query], k, { log: true }).logs?.[0]
  if (!log) return []
  const visited = new Set(log.visited)
  const pruned = new Set(log.pruned)
  const best: number[] = []
  let scanned = 0
  const out: TreeEvent[] = []
  const walk = (id: number) => {
    const node = tree.nodes[id]
    if (!node) return
    const bound = nodeBound(tree, id, query)
    const worst = () => (best.length >= k ? (best[k - 1] ?? Number.POSITIVE_INFINITY) : Number.POSITIVE_INFINITY)
    if (pruned.has(id)) {
      out.push({ action: 'prune', node: id, bound, worst: worst(), scanned })
      return
    }
    if (!visited.has(id)) return
    if (node.children.length === 0) {
      for (const i of node.points) best.push(dist[i] ?? Number.POSITIVE_INFINITY)
      best.sort((a, b) => a - b)
      best.length = Math.min(best.length, k)
      scanned += node.points.length
      out.push({ action: 'scan', node: id, bound, worst: worst(), scanned })
      return
    }
    const order = node.children
      .map((c, i) => ({ c, i, b: nodeBound(tree, c, query) }))
      .sort((a, b) => a.b - b.b || a.i - b.i)
    for (const { c } of order) walk(c)
  }
  walk(0)
  return out
}

export function TreeSearchFigure() {
  const t = useTokens()
  const { values, set } = useParams({ kind: 'kd' as 'kd' | 'ball', leafSize: 6, k: 5, n: 240 })
  const { kind, leafSize, k, n } = values
  const pts = usePoints(n, 1)
  const [query, setQuery] = useState<P2>([1.5, -0.5])
  const tree = useMemo(
    () => (kind === 'kd' ? kdTree(pts.rows, { leafSize }) : ballTree(pts.rows, { leafSize })),
    [pts, kind, leafSize],
  )
  const kk = Math.min(k, n)
  const dist = useMemo(() => Array.from(toFlat(cdist([query], pts.rows))), [query, pts])
  const events = useMemo(() => treeEvents(tree, query, kk, dist), [tree, query, kk, dist])
  const answer = useMemo(() => Array.from(toFlat(tree.query([query], kk).indices)), [tree, query, kk])
  const playback = usePlayback(events.length + 1, { fps: 60 })
  const at = Math.min(playback.frame, events.length)
  const seen = events.slice(0, at)
  const current = at > 0 ? (events[at - 1] ?? null) : null
  const leaves = useMemo(
    () => joined(tree.nodes.filter((nd) => nd.children.length === 0).map((nd) => outline(tree, nd.id))),
    [tree],
  )
  const drawn = useMemo(() => {
    const scans = seen.filter((v) => v.action === 'scan')
    return {
      scanned: joined(scans.map((v) => outline(tree, v.node))),
      pruned: joined(seen.filter((v) => v.action === 'prune').map((v) => outline(tree, v.node))),
      points: scans.flatMap((v) => tree.nodes[v.node]?.points ?? []),
    }
  }, [seen, tree])
  const worst = current ? current.worst : Number.POSITIVE_INFINITY
  const done = at === events.length
  const total = events.at(-1)?.scanned ?? 0
  const build = useCallback(
    (fig: Figure) => {
      const cur = current ? outline(tree, current.node) : null
      const radius = Number.isFinite(worst) ? circle(query[0], query[1], worst) : null
      const layers: Layer[] = [
        lines([
          {
            name: kind === 'kd' ? 'leaf boxes' : 'leaf balls',
            x: leaves.x,
            y: leaves.y,
            colour: t.muted,
            width: 0.75,
            opacity: 0.5,
          },
        ]),
        points([{ name: 'points', x: pts.xs, y: pts.ys, colour: t.muted, size: 4 }]),
        lines([
          { name: 'scanned leaves', x: drawn.scanned.x, y: drawn.scanned.y, colour: slot(t, 0), width: 1.5 },
          { name: 'pruned nodes', x: drawn.pruned.x, y: drawn.pruned.y, colour: slot(t, 1), width: 1, dash: 'dashed' },
        ]),
      ]
      if (drawn.points.length > 0)
        layers.push(
          points([{ name: 'distance computed', ...pointsOf(pts, drawn.points), colour: slot(t, 0), size: 5 }]),
        )
      if (cur) layers.push(lines([{ name: 'current node', x: cur.x, y: cur.y, colour: t.fg, width: 2 }]))
      if (radius)
        layers.push(
          lines([{ name: 'k-th best distance', x: radius.x, y: radius.y, colour: t.fg, width: 1, dash: 'dashed' }]),
        )
      if (done && answer.length > 0)
        layers.push(
          lines([
            {
              name: 'answer',
              x: answer.flatMap((i) => [query[0], pts.xs[i] ?? 0, Number.NaN]),
              y: answer.flatMap((i) => [query[1], pts.ys[i] ?? 0, Number.NaN]),
              colour: t.fg,
              width: 1.5,
            },
          ]),
        )
      return cartesian(layers, {
        figure: fig,
        aspect: 'equal',
        x: { label: 'x₀', limits: RANGE },
        y: { label: 'x₁', limits: RANGE },
      })
    },
    [current, tree, worst, query, leaves, pts, drawn, done, answer, kind, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Exact search by branch and bound: k-d trees and ball trees"
      purpose="A tree answers exactly while computing few distances: it visits the nearer child first and skips every node whose lower bound already exceeds the k-th best distance found."
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap items-end gap-3">
            <Choice
              label="1 · index"
              value={kind}
              options={[
                { value: 'kd' as const, label: 'k-d tree' },
                { value: 'ball' as const, label: 'ball tree' },
              ]}
              onChange={(v) => set({ kind: v })}
            />
            <NumberField
              label="leaf size"
              value={leafSize}
              onChange={(v) => set({ leafSize: v })}
              min={1}
              max={100}
              step={1}
              integer
              ladder={[2, 6, 16, 40]}
            />
            <NumberField
              label="2 · k"
              value={k}
              onChange={(v) => set({ k: v })}
              min={1}
              max={50}
              step={1}
              integer
              ladder={[1, 5, 10]}
            />
            <NumberField
              label="points"
              value={n}
              onChange={(v) => set({ n: v })}
              min={20}
              max={3000}
              step={1}
              integer
              ladder={[120, 240, 1000]}
            />
          </div>
          <Player controller={playback} stamp={(p) => (p === 0 ? 'start' : `${p}: ${events[p - 1]?.action ?? ''}`)} />
        </div>
      }
      playback={playback}
      readouts={[
        { label: 'visit', value: current ? `${current.action} node ${current.node}` : 'none yet' },
        { label: 'node bound', value: current ? f3(current.bound) : '—' },
        { label: 'k-th best distance', value: f3(worst) },
        { label: 'distances so far', value: `${drawn.points.length} of ${n}` },
        { label: 'distances in total', value: `${total} (${f3((100 * total) / n)}%)` },
        { label: 'nodes pruned', value: seen.filter((v) => v.action === 'prune').length },
        { label: 'tree nodes', value: tree.nodes.length },
      ]}
      caption={`omai ${kind === 'kd' ? 'kdTree' : 'ballTree'} and its logged query on ${n} clustered points (omai blobs). Faint: every leaf's ${kind === 'kd' ? 'bounding box (the box of its points; the split lines themselves are not exposed)' : 'ball'}. Play the search from its start: each scanned leaf (blue) adds its points to the candidates, the circle around the query is the k-th best distance so far, and a pruned node (dashed) is one whose ${kind === 'kd' ? 'box' : 'ball'} lies wholly outside that circle. The k answers are joined to the query when the search ends. Drag the query; raise the leaf size to trade fewer nodes for more distances per leaf.`}
    >
      <ResponsiveChart square build={build} overlay={<QueryHandle query={query} onChange={setQuery} colour={t.fg} />} />
    </FigureFrame>
  )
}

// ── LSH ──────────────────────────────────────────────────────────────────────────────────────────────────────────────

const HASH_GRID = Array.from({ length: 121 }, (_, i) => RANGE[0] + ((RANGE[1] - RANGE[0]) * i) / 120)

/** The hash boundaries of one table: contours between the integer values of each of its hash functions on a grid. */
function hashBoundaries(family: HashFamily, colour: string): Layer[] {
  const values = HASH_GRID.map((y) => HASH_GRID.map((x) => family.hash([x, y])))
  return Array.from({ length: family.k }, (_, j) => {
    const z = values.map((row) => row.map((h) => h[j] ?? 0))
    const flat = z.flat()
    const lo = Math.min(...flat)
    const hi = Math.max(...flat)
    const levels = Array.from({ length: hi - lo }, (_, i) => lo + i + 0.5)
    return levels.length > 0
      ? contours(z, { x: HASH_GRID, y: HASH_GRID, levels, colour, width: 1, labels: false, opacity: 0.6 })
      : null
  }).filter((l): l is Layer => l !== null)
}

export function LshFigure() {
  const t = useTokens()
  const { values, set } = useParams({
    family: 'pstable' as 'pstable' | 'hyperplane',
    hashes: 2,
    tables: 4,
    width: 4,
    table: 1,
    k: 5,
    seed: 1,
  })
  const { family, hashes, tables, width, k, seed } = values
  const table = Math.min(values.table, tables) - 1
  const pts = usePoints(240, 1)
  const [query, setQuery] = useState<P2>([2, 1])
  const key = useMemo(() => keyFromPath(0, 'lab-lsh', seed), [seed])
  const index = useMemo(
    () => lshIndex(pts.rows, { family, tables, k: hashes, w: width, key }),
    [pts, family, tables, hashes, width, key],
  )
  // The same tables lshIndex builds (one family per table, keyed by foldIn(key, table)), to draw and to bucket.
  const families = useMemo(
    () =>
      Array.from({ length: tables }, (_, l) =>
        family === 'hyperplane'
          ? randomHyperplanes(foldIn(key, l), 2, hashes)
          : pStableHash(foldIn(key, l), 2, hashes, { w: width }),
      ),
    [family, tables, hashes, width, key],
  )
  const buckets = useMemo(() => {
    const codeOf = (fam: HashFamily, x: readonly number[]) => fam.hash(x).join(',')
    const per = families.map((fam) => {
      const q = codeOf(fam, query)
      return pts.rows.flatMap((r, i) => (codeOf(fam, r) === q ? [i] : []))
    })
    return { per, any: [...new Set(per.flat())], code: families[table]?.hash(query).join(', ') ?? '' }
  }, [families, pts, query, table])
  const r = useMemo(() => index.query(query, k), [index, query, k])
  const exact = useMemo(
    () =>
      Array.from(
        toFlat(kNearest(pts.rows, [query], k, { metric: family === 'hyperplane' ? 'cosine' : 'euclidean' }).indices),
      ),
    [pts, query, k, family],
  )
  const found = new Set(r.indices)
  const hits = exact.filter((i) => found.has(i)).length
  const inBucket = buckets.per[table] ?? []
  const boundaryLayers = useMemo(
    () => (families[table] ? hashBoundaries(families[table], t.muted) : []),
    [families, table, t],
  )
  const missed = exact.filter((i) => !found.has(i))
  const build = useCallback(
    (fig: Figure) => {
      const layers: Layer[] = [
        ...boundaryLayers,
        points([{ name: 'points', x: pts.xs, y: pts.ys, colour: t.muted, size: 4 }]),
      ]
      if (buckets.any.length > 0)
        layers.push(
          points([{ name: 'candidates (any table)', ...pointsOf(pts, buckets.any), colour: slot(t, 1), size: 5 }]),
        )
      if (inBucket.length > 0)
        layers.push(
          points([{ name: "query's bucket (drawn table)", ...pointsOf(pts, inBucket), colour: slot(t, 0), size: 6 }]),
        )
      if (r.indices.length > 0)
        layers.push(points([{ name: `answer (${k})`, ...pointsOf(pts, r.indices), colour: t.fg, size: 9 }]))
      if (missed.length > 0)
        layers.push(
          points([
            { name: 'missed exact neighbours', ...pointsOf(pts, missed), colour: t.tab3, size: 9, symbol: 'triangle' },
          ]),
        )
      return cartesian(layers, {
        figure: fig,
        aspect: 'equal',
        x: { label: 'x₀', limits: RANGE },
        y: { label: 'x₁', limits: RANGE },
      })
    },
    [boundaryLayers, pts, buckets, inBucket, r, missed, k, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Locality-sensitive hashing: buckets from random projections"
      purpose="Near points share a hash more often than far ones; ANDing r hashes into a bucket keeps far points out, and ORing b tables brings near points back in."
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap items-end gap-3">
            <Select
              label="1 · family"
              value={family}
              options={[
                { value: 'pstable' as const, label: 'p-stable (Euclidean)' },
                { value: 'hyperplane' as const, label: 'random hyperplanes (cosine)' },
              ]}
              onChange={(v) => set({ family: v })}
            />
            <NumberField
              label="hashes per table r"
              value={hashes}
              onChange={(v) => set({ hashes: v })}
              min={1}
              max={12}
              step={1}
              integer
              ladder={[1, 2, 4]}
            />
            <NumberField
              label="tables b"
              value={tables}
              onChange={(v) => set({ tables: v })}
              min={1}
              max={32}
              step={1}
              integer
              ladder={[1, 4, 8, 16]}
            />
            {family === 'pstable' && (
              <NumberField
                label="bucket width w"
                value={width}
                onChange={(v) => set({ width: v })}
                min={0.1}
                max={40}
                step={0.1}
                log
                ladder={[2, 4, 8]}
              />
            )}
          </div>
          <div className="flex flex-wrap items-end gap-3">
            <NumberField
              label="2 · table drawn"
              value={Math.min(values.table, tables)}
              onChange={(v) => set({ table: v })}
              min={1}
              max={tables}
              step={1}
              integer
            />
            <NumberField label="k" value={k} onChange={(v) => set({ k: v })} min={1} max={30} step={1} integer />
            <NumberField
              label="seed"
              value={seed}
              onChange={(v) => set({ seed: v })}
              min={0}
              max={9999}
              step={1}
              integer
            />
          </div>
        </div>
      }
      readouts={[
        { label: "query's bucket, drawn table", value: `${inBucket.length} points` },
        { label: 'candidates over all tables', value: `${r.stats.candidates} of ${pts.xs.length}` },
        { label: `recall@${k}`, value: f3(hits / k) },
        { label: 'distances computed', value: r.stats.distanceEvaluations },
        { label: 'bucket key', value: buckets.code },
      ]}
      caption={`omai lshIndex with ${family === 'hyperplane' ? 'randomHyperplanes' : 'pStableHash'} families: ${tables} tables of ${hashes} hashes. The grey lines are the drawn table's hash boundaries (${family === 'hyperplane' ? 'one line through the origin per hash: the sign of a random projection' : `the cells of ⌊(aᵀx + b)/w⌋ along each random direction, w = ${f3(width)}`}), traced on a grid from the table's own hash function; the points sharing the query's cell in that table are blue, the candidates from every table orange, and the ${k} answers (reranked by exact ${family === 'hyperplane' ? 'cosine' : 'Euclidean'} distance) are ink marks. Exact neighbours (omai kNearest) the hashing missed are red triangles. Drag the query; add tables to raise recall, add hashes per table to shrink the buckets.`}
    >
      <ResponsiveChart square build={build} overlay={<QueryHandle query={query} onChange={setQuery} colour={t.fg} />} />
    </FigureFrame>
  )
}

// ── HNSW ─────────────────────────────────────────────────────────────────────────────────────────────────────────────

export function HnswFigure() {
  const t = useTokens()
  const { values, set } = useParams({ M: 5, efConstruction: 32, seed: 1, ef: 8, k: 5 })
  const { M, efConstruction, seed, ef, k } = values
  const pts = usePoints(300, 2)
  const [query, setQuery] = useState<P2>([-3, 4])
  const index = useMemo(
    () => hnswIndex(pts.rows, { m: M, efConstruction, key: keyFromPath(0, 'lab-hnsw', seed) }),
    [pts, M, efConstruction, seed],
  )
  const r = useMemo(() => index.search(query, k, { ef, log: true }), [index, query, k, ef])
  const topLayer = index.levels[index.entryPoint] ?? 0
  // The search as one sequence of distance evaluations, layer by layer from the top.
  const events = useMemo(
    () => (r.log?.visited ?? []).flatMap((seen, i) => seen.map((node) => ({ layer: topLayer - i, node }))),
    [r, topLayer],
  )
  const playback = usePlayback(events.length + 1, { fps: 60 })
  const at = Math.min(playback.frame, events.length)
  const done = at === events.length
  const exact = useMemo(() => Array.from(toFlat(kNearest(pts.rows, [query], k).indices)), [pts, query, k])
  const found = new Set(r.indices)
  const recall = exact.filter((i) => found.has(i)).length / k
  const layers = Array.from({ length: Math.min(4, topLayer + 1) }, (_, i) => Math.min(topLayer, 3) - i)
  const shown = useMemo(
    () =>
      layers.map((l) => {
        const members: number[] = []
        for (let i = 0; i < index.size; i++) if ((index.levels[i] ?? 0) >= l) members.push(i)
        const lx: number[] = []
        const ly: number[] = []
        for (const i of members)
          for (const j of index.links[i]?.[l] ?? [])
            if (j > i || !(index.links[j]?.[l] ?? []).includes(i)) {
              lx.push(pts.xs[i] ?? 0, pts.xs[j] ?? 0, Number.NaN)
              ly.push(pts.ys[i] ?? 0, pts.ys[j] ?? 0, Number.NaN)
            }
        const walk = events
          .slice(0, at)
          .filter((e) => e.layer === l)
          .map((e) => e.node)
        const entry = r.log?.path[topLayer - l] ?? index.entryPoint
        return { l, members, lx, ly, walk, entry }
      }),
    // eslint-disable-next-line react-hooks/exhaustive-deps -- layers follows topLayer
    [index, pts, events, at, r, topLayer],
  )
  const current = at > 0 ? events[at - 1] : null
  const builders = useMemo(
    () =>
      shown.map(({ l, members, lx, ly, walk, entry }) => (fig: Figure) => {
        const ls: Layer[] = [
          lines([{ name: 'links', x: lx, y: ly, colour: t.muted, width: 0.75, opacity: 0.6 }]),
          points([{ name: 'points', ...pointsOf(pts, members), colour: t.muted, size: 4 }]),
        ]
        if (walk.length > 0)
          ls.push(points([{ name: 'distance computed', ...pointsOf(pts, walk), colour: slot(t, 1), size: 6 }]))
        ls.push(points([{ name: 'layer entry', ...pointsOf(pts, [entry]), colour: t.fg, size: 9, symbol: 'diamond' }]))
        if (l === 0 && done)
          ls.push(points([{ name: 'answer', ...pointsOf(pts, r.indices), colour: slot(t, 0), size: 9 }]))
        return cartesian(ls, {
          figure: fig,
          title: `layer ${l} (${members.length} points)`,
          legend: false,
          aspect: 'equal',
          x: { label: 'x₀', limits: RANGE },
          y: { label: 'x₁', limits: RANGE },
        })
      }),
    [shown, pts, done, r, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="HNSW: a greedy walk down a hierarchy of proximity graphs"
      purpose="The sparse upper layers have long links that cross the space in a few hops; each layer's walk starts where the one above ended, and the dense bottom layer refines with a beam of width ef."
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap items-end gap-3">
            <NumberField
              label="1 · links per point M"
              value={M}
              onChange={(v) => set({ M: v })}
              min={2}
              max={32}
              step={1}
              integer
              ladder={[3, 5, 8, 16]}
            />
            <NumberField
              label="build beam"
              value={efConstruction}
              onChange={(v) => set({ efConstruction: v })}
              min={1}
              max={400}
              step={1}
              integer
              ladder={[16, 32, 100]}
            />
            <NumberField
              label="seed"
              value={seed}
              onChange={(v) => set({ seed: v })}
              min={0}
              max={9999}
              step={1}
              integer
            />
            <NumberField
              label="2 · beam width ef"
              value={ef}
              onChange={(v) => set({ ef: v })}
              min={1}
              max={200}
              step={1}
              integer
              ladder={[1, 8, 32]}
            />
            <NumberField label="k" value={k} onChange={(v) => set({ k: v })} min={1} max={30} step={1} integer />
          </div>
          <Player
            controller={playback}
            stamp={(p) => (p === 0 ? 'entry' : `${p}: layer ${events[p - 1]?.layer ?? ''}`)}
          />
        </div>
      }
      playback={playback}
      readouts={[
        { label: 'layers', value: topLayer + 1 },
        {
          label: 'evaluating',
          value: current ? `node ${current.node} on layer ${current.layer}` : `entry ${index.entryPoint}`,
        },
        { label: 'distances (search)', value: `${r.log?.distanceEvaluations ?? 0} of ${index.size}` },
        { label: `recall@${k}`, value: f3(recall) },
      ]}
      caption={`omai hnswIndex (M = ${M}, layer 0 allows ${2 * M}) and its logged search on ${index.size} points (omai blobs); panels show layers ${layers.join(', ')} (top first; a point lives on every layer up to its random top layer). Playing the search marks each point whose distance it computes (orange), layer by layer: on an upper layer the walk moves to the nearest neighbour until none is nearer, then drops a layer from there (each layer's entry is the ink diamond); on layer 0 a beam keeps the ef best (omai uses at least k). The answer (blue) is marked when the search ends. Drag the query on the first panel; with a small beam the bottom walk can stop short.`}
    >
      <div
        className={`grid grid-cols-1 gap-2 ${shown.length > 1 ? 'sm:grid-cols-2' : ''} ${shown.length > 2 ? 'lg:grid-cols-4' : ''}`}
      >
        {builders.map((b, i) => (
          <ResponsiveChart
            key={shown[i]?.l ?? i}
            square
            build={b}
            overlay={i === 0 ? <QueryHandle query={query} onChange={setQuery} colour={t.fg} /> : undefined}
          />
        ))}
      </div>
    </FigureFrame>
  )
}

// ── Benchmark ────────────────────────────────────────────────────────────────────────────────────────────────────────

type AnnMethod = 'kd-tree' | 'lsh' | 'ivf' | 'pq' | 'hnsw'
const ANN_METHODS: readonly AnnMethod[] = ['kd-tree', 'lsh', 'ivf', 'pq', 'hnsw']
const METHOD_LABEL: Record<AnnMethod, string> = {
  'kd-tree': 'k-d tree (leaf size)',
  lsh: 'LSH (tables)',
  ivf: 'IVF (probes)',
  pq: 'PQ (codewords)',
  hnsw: 'HNSW (ef)',
}
type BenchPoint = { setting: number; recall: number; queriesPerSecond: number; distancesPerQuery: number }
type BenchCurve = { method: AnnMethod; buildSeconds: number; points: BenchPoint[] }
type Bench = { bruteForce: { queriesPerSecond: number; distancesPerQuery: number }; curves: BenchCurve[] }

/**
 * The recall-against-cost study: each index of omai-engine at several settings of its knob, on 100 held-out queries,
 * with recall@k against brute force (kNearest). Yields its progress after every setting.
 */
function* annStudy(n: number, dim: number, k: number, onCurve: (c: BenchCurve) => void): Generator<number, Bench> {
  const g = generate(blobs, {
    knobs: { n: n + 100, centers: 10, nFeatures: dim },
    key: keyFromPath(0, 'lab-ann-bench'),
  })
  const all = toArray(g.data.x as Parameters<typeof toArray>[0]) as number[][]
  const data = all.slice(0, n)
  const queries = all.slice(n)
  const nq = queries.length
  const now = () => performance.now()
  let t0 = now()
  const exactIdx = toArray(kNearest(data, queries, k).indices) as number[][]
  const bruteSeconds = (now() - t0) / 1000
  const exactDist = toArray(kNearest(data, queries, k).distances) as number[][]
  const recallOf = (got: readonly (readonly number[])[]) =>
    got.reduce((s, ids, q) => {
      const truth = new Set(exactIdx[q] ?? [])
      return s + ids.filter((i) => truth.has(i)).length / k
    }, 0) / nq
  const curves: BenchCurve[] = []
  const total = 3 + 5 + 5 + 3 + 4
  let done = 0
  const finish = (c: BenchCurve) => {
    curves.push(c)
    onCurve(c)
  }
  // k-d trees by leaf size (exact: recall 1, the cost changes).
  {
    const c: BenchCurve = { method: 'kd-tree', buildSeconds: 0, points: [] }
    for (const leafSize of [4, 16, 64]) {
      t0 = now()
      const tree = kdTree(data, { leafSize })
      c.buildSeconds = (now() - t0) / 1000
      t0 = now()
      const r = tree.query(queries, k, { log: true })
      const s = (now() - t0) / 1000
      const ids = toArray(r.indices) as number[][]
      const dpq = (r.logs ?? []).reduce((a, l) => a + l.distanceEvaluations, 0) / nq
      c.points.push({ setting: leafSize, recall: recallOf(ids), queriesPerSecond: nq / s, distancesPerQuery: dpq })
      yield ++done / total
    }
    finish(c)
  }
  // LSH by tables: 4 p-stable hashes per table, width 4 times the mean distance to the k-th neighbour.
  {
    const w = (4 * exactDist.reduce((s, d) => s + (d[k - 1] ?? 0), 0)) / nq
    const c: BenchCurve = { method: 'lsh', buildSeconds: 0, points: [] }
    for (const tables of [1, 2, 4, 8, 16]) {
      t0 = now()
      const index = lshIndex(data, { family: 'pstable', tables, k: 4, w, key: keyFromPath(0, 'lab-ann-lsh') })
      c.buildSeconds = (now() - t0) / 1000
      t0 = now()
      const rs = queries.map((q) => index.query(q, k))
      const s = (now() - t0) / 1000
      const dpq = rs.reduce((a, r) => a + r.stats.distanceEvaluations, 0) / nq
      c.points.push({
        setting: tables,
        recall: recallOf(rs.map((r) => r.indices)),
        queriesPerSecond: nq / s,
        distancesPerQuery: dpq,
      })
      yield ++done / total
    }
    finish(c)
  }
  // IVF by lists probed.
  {
    t0 = now()
    const index = ivfIndex(data, { key: keyFromPath(0, 'lab-ann-ivf') })
    const c: BenchCurve = { method: 'ivf', buildSeconds: (now() - t0) / 1000, points: [] }
    for (const nprobe of [1, 2, 4, 8, 16]) {
      t0 = now()
      const rs = queries.map((q) => index.search(q, k, { nprobe }))
      const s = (now() - t0) / 1000
      const dpq = rs.reduce((a, r) => a + r.stats.candidates, 0) / nq + index.lists
      c.points.push({
        setting: nprobe,
        recall: recallOf(rs.map((r) => r.indices)),
        queriesPerSecond: nq / s,
        distancesPerQuery: dpq,
      })
      yield ++done / total
    }
    finish(c)
  }
  // PQ (exhaustive asymmetric distances) by codewords per subspace.
  {
    const m = [4, 2, 1].find((v) => dim % v === 0) ?? 1
    const c: BenchCurve = { method: 'pq', buildSeconds: 0, points: [] }
    for (const codewords of [16, 64, 256]) {
      t0 = now()
      const pq = productQuantiser(data, { m, k: Math.min(codewords, n), key: keyFromPath(0, 'lab-ann-pq') })
      const codes = pq.encode(data)
      c.buildSeconds = (now() - t0) / 1000
      t0 = now()
      const ids = queries.map((q) => {
        const d = pq.asymmetricDistances(q, codes)
        return Array.from(d.keys())
          .sort((a, b) => (d[a] ?? 0) - (d[b] ?? 0))
          .slice(0, k)
      })
      const s = (now() - t0) / 1000
      c.points.push({ setting: codewords, recall: recallOf(ids), queriesPerSecond: nq / s, distancesPerQuery: n })
      yield ++done / total
    }
    finish(c)
  }
  // HNSW by beam width.
  {
    t0 = now()
    const index = hnswIndex(data, { m: 8, efConstruction: 64, key: keyFromPath(0, 'lab-ann-hnsw') })
    const c: BenchCurve = { method: 'hnsw', buildSeconds: (now() - t0) / 1000, points: [] }
    yield done / total
    for (const ef of [k, 2 * k, 4 * k, 8 * k]) {
      t0 = now()
      const rs = queries.map((q) => index.search(q, k, { ef, log: true }))
      const s = (now() - t0) / 1000
      const dpq = rs.reduce((a, r) => a + (r.log?.distanceEvaluations ?? 0), 0) / nq
      c.points.push({
        setting: ef,
        recall: recallOf(rs.map((r) => r.indices)),
        queriesPerSecond: nq / s,
        distancesPerQuery: dpq,
      })
      yield ++done / total
    }
    finish(c)
  }
  return { bruteForce: { queriesPerSecond: nq / bruteSeconds, distancesPerQuery: n }, curves }
}

export function BenchmarkFigure() {
  const t = useTokens()
  const { values, set } = useParams({ n: 3000, dim: 16, k: 10, cost: 'qps' as 'qps' | 'distances' })
  const { n, dim, k } = values
  const qps = values.cost === 'qps'
  // Curves appear as their method finishes; a replaced run's curves are dropped.
  const [partial, setPartial] = useState<{ key: string; curves: BenchCurve[] }>({ key: '', curves: [] })
  const runKey = `${n}-${dim}-${k}`
  const keyRef = useRef(runKey)
  keyRef.current = runKey
  const stages = useMemo(
    () => [
      {
        name: 'benchmark',
        run: () =>
          annStudy(n, dim, k, (c) => {
            if (keyRef.current !== runKey) return
            setPartial((p) =>
              p.key === runKey ? { key: runKey, curves: [...p.curves, c] } : { key: runKey, curves: [c] },
            )
          }),
      },
    ],
    [n, dim, k, runKey],
  )
  const job = useJob<Bench>({ stages, inputs: [stages] })
  const snap = job.phase === 'done' ? job.result : undefined
  const curves = snap?.curves ?? (partial.key === runKey ? partial.curves : [])
  const value = (p: { queriesPerSecond: number; distancesPerQuery: number }) =>
    qps ? p.queriesPerSecond : p.distancesPerQuery
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          ...(snap
            ? [
                lines([
                  {
                    name: 'brute force',
                    x: [0, 1.02],
                    y: [value(snap.bruteForce), value(snap.bruteForce)],
                    colour: t.fg,
                    dash: 'dashed' as const,
                    width: 1,
                  },
                ]),
              ]
            : []),
          ...curves.map((c) =>
            lines([
              {
                name: METHOD_LABEL[c.method],
                x: c.points.map((p) => p.recall),
                y: c.points.map((p) => value(p)),
                colour: slot(t, ANN_METHODS.indexOf(c.method)),
                markers: true,
              },
            ]),
          ),
        ],
        {
          figure: fig,
          x: { label: `recall@${k}`, limits: [0, 1.02] },
          y: { label: qps ? 'queries per second (log)' : 'distances per query (log)', scale: 'log' },
        },
      ),
    // eslint-disable-next-line react-hooks/exhaustive-deps -- value follows qps
    [snap, curves, qps, k, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Recall against speed, method by method"
      purpose="Every approximate index trades recall for speed through one knob; in a few dimensions trees win outright, and as dimensions grow the graph and quantisation indexes take over."
      controls={
        <div className="flex flex-wrap items-end gap-3">
          <NumberField
            label="1 · points"
            value={n}
            onChange={(v) => set({ n: v })}
            min={200}
            max={20000}
            step={1}
            integer
            ladder={[1000, 3000, 10000]}
          />
          <NumberField
            label="dimensions"
            value={dim}
            onChange={(v) => set({ dim: v })}
            min={2}
            max={100}
            step={1}
            integer
            ladder={[2, 8, 16, 64]}
          />
          <NumberField
            label="k"
            value={k}
            onChange={(v) => set({ k: v })}
            min={1}
            max={100}
            step={1}
            integer
            ladder={[1, 10]}
          />
          <Choice
            label="2 · cost axis"
            value={values.cost}
            options={[
              { value: 'qps' as const, label: 'queries per second' },
              { value: 'distances' as const, label: 'distances per query' },
            ]}
            onChange={(v) => set({ cost: v })}
          />
        </div>
      }
      readouts={
        snap
          ? [
              {
                label: 'brute force',
                value: `${f3(snap.bruteForce.queriesPerSecond)} q/s, ${f3(snap.bruteForce.distancesPerQuery)} distances`,
              },
              ...snap.curves.map((c) => ({ label: `${c.method} build`, value: `${f3(c.buildSeconds * 1000)} ms` })),
            ]
          : [{ label: 'status', value: job.phase === 'running' ? `building… ${Math.round(100 * job.progress)}%` : '—' }]
      }
      caption={`A study composed from omai-engine's indexes on the page's main thread (in slices between settings): ${n} points from 10 Gaussian clusters in ${dim} dimensions (omai blobs), 100 held-out queries. Each curve is one index at several settings of its knob, from cheap to thorough: k-d tree leaf sizes 4, 16, 64 (exact); LSH with 1 to 16 tables of 4 p-stable hashes, width 4 times the mean k-th neighbour distance; IVF probing 1 to 16 of √n lists (its distances count the centroids); PQ codebooks of 16, 64, 256 codewords per subspace with exhaustive asymmetric distances (one table lookup sum counted as a distance); HNSW with M = 8, build beam 64 and ef from k to 8k. Brute force (omai kNearest) is the dashed line. Recall@k is against brute force. Times are this machine's; the distance counts are not, so switch the cost axis to compare without timing noise. Methods appear as they finish.`}
    >
      <ResponsiveChart aspect={1.6} build={build} />
    </FigureFrame>
  )
}
