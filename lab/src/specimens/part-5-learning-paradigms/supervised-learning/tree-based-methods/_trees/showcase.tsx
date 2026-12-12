/**
 * Showcase: decision trees, grown, inspected and pruned, on omai-engine's tree internals. The growth is
 * `growTree` (the stepped `growTreeAlgorithm` run to the end): its final state numbers nodes in the order they
 * were decided, so step k shows the nodes decided before it, and the record (`treeRecordOf`) keeps every node's rows,
 * class counts, impurity and every candidate split it evaluated. Pruning steps `weakestLinkAlgorithm` (the
 * cost-complexity path, one weakest link per step); predictions are `predictTree` of `collapseTree`; regions are
 * `nodeRegions`; a query's path is `decisionPath`; the drawn tree is `treeToStructure`.
 */
import { useCallback, useEffect, useMemo, useState } from 'react'
import { makeFromRecipe, type Dataset } from 'omai-engine/data'
import { blobs, circles, moons, xor } from 'omai-engine/datasets'
import { accuracyScore } from 'omai-engine/metrics'
import { iterate } from 'omai-engine/trace'
import { structure, type Paint, type Structure, type StructureEdge, type StructureNode } from 'omai-engine/scene'
import { toFlat } from 'omai-engine/tensor'
import {
  collapseTree,
  decisionPath,
  growTree,
  nodeRegions,
  predictTree,
  treeData,
  treeToStructure,
  weakestLinkAlgorithm,
  type FittedTree,
  type GrowOptions,
  type Growth,
} from 'omai-engine/trees'
import { cartesian, histogram, lines, points, polygons, type Polygon } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  Choice,
  ControlPanel,
  DraggableLine,
  DraggablePoints,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  Select,
  StructureView,
  Toggle,
  usePlayback,
  useParams,
  useTokens,
} from 'omai-render/react'
import type { Tokens } from 'omai-render/theme'
import { slot } from '@lab/kit/plot/data'

// ── Data: noisy, so a fully grown tree overfits ──────────────────────────────────────────────────────────────────

type SetName = 'moons' | 'circles' | 'xor' | 'blobs'
const SETS: Record<SetName, { label: string; knobs: Record<string, number> }> = {
  moons: { label: 'two moons', knobs: { n: 240, noise: 0.3 } },
  circles: { label: 'two circles', knobs: { n: 240, noise: 0.15, factor: 0.55 } },
  xor: { label: 'XOR', knobs: { n: 240, noise: 0.6 } },
  blobs: { label: 'three blobs', knobs: { n: 240, centers: 3, clusterStd: 1.1 } },
}
const SET_OPTIONS = (Object.keys(SETS) as SetName[]).map((value) => ({ value, label: SETS[value].label }))
const GENERATORS = { moons, circles, xor, blobs }
const FEATURES = ['x₀', 'x₁']

interface Data {
  readonly x: number[][]
  readonly labels: number[]
  readonly vx: number[][]
  readonly vy: number[]
  readonly names: string[]
  readonly lower: [number, number]
  readonly upper: [number, number]
}

/** Training (seed 0) and validation (seed 1) draws of one generator, with label noise from the recipe modifier. */
function makeData(name: SetName, noise: number): Data {
  const draw = (seed: number) => {
    const made = makeFromRecipe(
      {
        generator: name,
        knobs: SETS[name].knobs,
        seed,
        modifiers: noise > 0 ? [{ name: 'labelNoise', knobs: { rate: noise } }] : [],
      },
      { generators: GENERATORS },
    )
    const data = classificationOf(made.data)
    const f = toFlat(data.x)
    const y = toFlat(data.y)
    return { x: y.map((_, i) => [f[2 * i], f[2 * i + 1]]), y }
  }
  const train = draw(0)
  const valid = draw(1)
  const all = [...train.x, ...valid.x]
  const pad = (v: number[]): [number, number] => {
    const lo = Math.min(...v)
    const hi = Math.max(...v)
    return [lo - 0.08 * (hi - lo), hi + 0.08 * (hi - lo)]
  }
  const a = pad(all.map((r) => r[0]))
  const b = pad(all.map((r) => r[1]))
  const k = 1 + Math.max(...train.y, ...valid.y)
  return {
    x: train.x,
    labels: train.y,
    vx: valid.x,
    vy: valid.y,
    names: Array.from({ length: k }, (_, c) => `class ${c}`),
    lower: [a[0], b[0]],
    upper: [a[1], b[1]],
  }
}

// ── The tree and how to read it ──────────────────────────────────────────────────────────────────────────────────

type Grown = ReturnType<typeof growTree>
type RecordNode = Grown['nodes'][number]
type Criterion = 'gini' | 'entropy'
interface Hyper {
  readonly criterion: Criterion
  readonly growth: Growth
  readonly maxDepth: number
  readonly minSamplesLeaf: number
  readonly maxLeaves: number
}

function grow(data: Data, h: Hyper) {
  const options: GrowOptions = {
    criterion: h.criterion,
    splitter: 'best',
    growth: h.growth,
    maxDepth: h.maxDepth,
    minSamplesSplit: 2,
    minSamplesLeaf: h.minSamplesLeaf,
    minWeightFractionLeaf: 0,
    maxFeatures: 'all',
    minImpurityDecrease: 0,
    ...(h.maxLeaves > 0 ? { maxLeafNodes: h.maxLeaves } : {}),
  }
  const g = growTree(treeData({ x: data.x, y: data.labels }, true, 'lab trees'), options)
  return { ...g, decided: g.state.decided }
}

const f3 = (v: number) => (Number.isFinite(v) ? Number(v.toPrecision(3)).toString() : '—')
const argmax = (v: readonly number[]) => v.reduce((b, x, i) => (x > (v[b] ?? -Infinity) ? i : b), 0)
const share = (v: readonly number[], c: number) =>
  (v[c] ?? 0) /
  Math.max(
    1e-12,
    v.reduce((a, b) => a + b, 0),
  )
const isInternal = (tree: FittedTree, v: number) => (tree.left[v] ?? -1) >= 0

/** Why a leaf stopped, read from its record and the growth limits (the grower records the split, not the reason). */
function stopReason(n: RecordNode, h: Hyper, waiting: boolean): string {
  if (n.impurity <= 1e-12) return 'it is pure'
  if (waiting) return 'the leaf budget is spent'
  if (n.depth >= h.maxDepth) return 'it is at the maximum depth'
  if (n.samples < Math.max(2, 2 * h.minSamplesLeaf)) return 'it has too few rows to split'
  if (n.candidates.length === 0) return 'no threshold leaves enough rows on both sides'
  return 'no split decreases impurity'
}

/** One sentence explaining the decision recorded at a node. */
function explainNode(nodes: readonly RecordNode[], id: number, names: readonly string[], why: string | null): string {
  const n = nodes[id]
  const c = argmax(n.value)
  if (!n.split)
    return `node ${id} is a leaf: ${why ?? 'it stops'}. It holds ${n.samples} rows and predicts ${names[c] ?? c} (share ${f3(share(n.value, c))}).`
  const chosen = n.split.feature
  const parts = bestPerFeature(n)
    .filter((b) => b.decrease > -Infinity)
    .sort((a, b) => b.decrease - a.decrease)
    .map((b) =>
      b.feature === chosen
        ? `best on ${FEATURES[b.feature]} gives Δ = ${f3(b.decrease)}`
        : `best on ${FEATURES[b.feature]} (at ${f3(b.threshold)}) gives ${f3(b.decrease)}`,
    )
  return `split node ${id} on ${FEATURES[chosen]} ≤ ${f3(n.split.threshold)}: ${parts.join(' · ')} → ${FEATURES[chosen]} chosen.`
}

/** Each feature's best candidate split at a node. */
function bestPerFeature(n: RecordNode) {
  return FEATURES.map((_, f) =>
    n.candidates
      .filter((c) => c.feature === f)
      .reduce((b, c) => (c.decrease > b.decrease ? { feature: f, threshold: c.threshold, decrease: c.decrease } : b), {
        feature: f,
        threshold: Number.NaN,
        decrease: -Infinity,
      }),
  )
}

/** The view of a tree at one moment: the nodes shown, which of them are leaves now, and the leaves' boxes. */
interface Moment {
  /** Nodes drawn (decided or waiting), by final id. */
  readonly shown: (v: number) => boolean
  /** Per node: 1 when it is a leaf of the tree at this moment. */
  readonly leafNow: number[]
}

/** A query point's path through the tree at a moment, stopping at the first leaf of that moment. */
function pathAt(tree: FittedTree, m: Moment, q: readonly [number, number]): number[] {
  const full = decisionPath(tree, [[q[0], q[1]]])[0] ?? [0]
  const stop = full.findIndex((v) => m.leafNow[v] === 1)
  return stop < 0 ? full : full.slice(0, stop + 1)
}

// ── Drawing ─────────────────────────────────────────────────────────────────────────────────────────────────────

const box = (lo: readonly number[], hi: readonly number[], d: Data): [[number, number], [number, number]] => [
  [Math.max(lo[0], d.lower[0]), Math.max(lo[1], d.lower[1])],
  [Math.min(hi[0], d.upper[0]), Math.min(hi[1], d.upper[1])],
]
const corners = ([[x0, y0], [x1, y1]]: [[number, number], [number, number]]): [number, number][] => [
  [x0, y0],
  [x1, y0],
  [x1, y1],
  [x0, y1],
]

/** A resolved theme colour (#rrggbb) as a scene paint. */
const hex = (c: string): Paint => c as `#${string}`

/** The classification data a recipe makes. */
function classificationOf(d: Dataset): Extract<Dataset, { kind: 'classification' }> {
  if (d.kind !== 'classification') throw new Error(`the recipe made ${d.kind} data, not classification`)
  return d
}

/** The tree as a diagram: nodes not yet shown left out, waiting or cut nodes dashed, the selection outlined. */
function treeStructure(
  t: Tokens,
  tree: FittedTree,
  names: readonly string[],
  m: Moment,
  marks: { active: ReadonlySet<number>; selected: number | null; path: readonly number[] },
): Structure {
  const base = treeToStructure(tree, FEATURES, names)
  const nodes: StructureNode[] = base.nodes
    .filter((n) => m.shown(Number(n.id)))
    .map((n) => {
      const v = Number(n.id)
      const cutHere = m.leafNow[v] === 1 && isInternal(tree, v)
      const c = argmax(tree.value[v] ?? [])
      return {
        ...n,
        label: cutHere ? `${names[c] ?? c} (cut)` : n.label,
        role: m.leafNow[v] === 1 ? ('leaf' as const) : n.role,
        look: {
          ...(m.leafNow[v] === 1 ? { fill: hex(slot(t, c)), fillOpacity: 0.25 } : {}),
          ...(cutHere ? { dash: [4, 3] } : {}),
          ...(marks.active.has(v) ? { stroke: hex(t.accent), strokeWidth: 2.5 } : {}),
          ...(marks.selected === v || marks.path.includes(v)
            ? { stroke: hex(t.fg), strokeWidth: 2.5, fontWeight: 'bold' as const }
            : {}),
        },
      }
    })
  const ids = new Set(nodes.map((n) => n.id))
  const onPath = (e: StructureEdge) => marks.path.includes(Number(e.from)) && marks.path.includes(Number(e.to))
  const edges: StructureEdge[] = base.edges
    .filter((e) => ids.has(e.from) && ids.has(e.to) && m.leafNow[Number(e.from)] !== 1)
    .map((e) => ({
      ...e,
      label: e.label === 'true' ? 'yes' : 'no',
      ...(onPath(e) ? { look: { stroke: hex(t.fg), strokeWidth: 2.5 } } : {}),
    }))
  return structure('decision-tree', nodes, edges, { direction: 'down' })
}

type PickMode = 'none' | 'node' | 'point'
const PICKS: { value: PickMode; label: string }[] = [
  { value: 'none', label: 'none' },
  { value: 'node', label: 'node (click the tree)' },
  { value: 'point', label: 'query point (click the scatter)' },
]

interface Selection {
  readonly pick: PickMode
  readonly node: number
  readonly qx: number
  readonly qy: number
}

/** The scatter: the leaves' regions, the selected node's region and its ancestors' boxes, the points and the query. */
function scatterChart(
  t: Tokens,
  fig: Figure,
  d: Data,
  tree: FittedTree,
  m: Moment,
  focus: number | null,
  chain: readonly number[],
  wrong: readonly number[],
  outlines: boolean,
  focusRows: readonly number[] | null,
) {
  const regions = nodeRegions(tree)
  const leaves: Polygon[] = tree.feature
    .map((_, v) => v)
    .filter((v) => m.shown(v) && m.leafNow[v] === 1)
    .map((v) => ({
      points: corners(box(regions[v].lower, regions[v].upper, d)),
      colour: slot(t, argmax(tree.value[v] ?? [])),
      opacity: 0.2,
      edges: outlines,
    }))
  const layers = [polygons(leaves)]
  if (focus !== null) {
    const b = box(regions[focus].lower, regions[focus].upper, d)
    layers.push(
      polygons([{ points: corners(b), colour: slot(t, argmax(tree.value[focus] ?? [])), opacity: 0.25, edges: false }]),
    )
    // The focus node's own split, dashed across its box.
    if (m.leafNow[focus] !== 1 && isInternal(tree, focus)) {
      const f = tree.feature[focus]
      const th = tree.threshold[focus]
      layers.push(
        lines([
          f === 0
            ? { name: 'split', x: [th, th], y: [b[0][1], b[1][1]], colour: t.fg, dash: 'dashed', width: 2 }
            : { name: 'split', x: [b[0][0], b[1][0]], y: [th, th], colour: t.fg, dash: 'dashed', width: 2 },
        ]),
      )
    }
  }
  // Every region on the way to the selected node, from the root's child down, thicker the deeper.
  layers.push(
    lines(
      chain.slice(1).map((v, k, all) => {
        const c = corners(box(regions[v].lower, regions[v].upper, d))
        const ring = [...c, c[0]]
        return {
          name: `region of node ${v}`,
          x: ring.map((p) => p[0]),
          y: ring.map((p) => p[1]),
          colour: t.fg,
          width: 1 + (2.5 * (k + 1)) / all.length,
          dash: k === all.length - 1 ? ('solid' as const) : ('dashed' as const),
        }
      }),
    ),
  )
  // Points keep their true class's colour; circles are classified correctly at this moment, squares wrongly.
  const inside = focusRows === null ? null : new Set(focusRows)
  const sets = d.names.flatMap((name, c) =>
    [0, 1].map((w) => {
      const idx = d.labels.flatMap((y, i) => (y === c && wrong[i] === w ? [i] : []))
      return {
        name: `${name}${w ? ' (wrong)' : ''}`,
        x: idx.map((i) => d.x[i][0]),
        y: idx.map((i) => d.x[i][1]),
        colour: slot(t, c),
        symbol: w ? 'rect' : 'circle',
        size: 6,
        opacity: 1,
        idx,
      }
    }),
  )
  const shown = sets
    .flatMap((s) => {
      if (!inside) return [s]
      const inIdx = s.idx.filter((i) => inside.has(i))
      const outIdx = s.idx.filter((i) => !inside.has(i))
      return [
        { ...s, idx: inIdx, x: inIdx.map((i) => d.x[i][0]), y: inIdx.map((i) => d.x[i][1]) },
        {
          ...s,
          name: `${s.name}, elsewhere`,
          idx: outIdx,
          x: outIdx.map((i) => d.x[i][0]),
          y: outIdx.map((i) => d.x[i][1]),
          size: 4,
          opacity: 0.35,
        },
      ]
    })
    .filter((s) => s.x.length > 0)
    .map(({ name, x, y, colour, symbol, size, opacity }) => ({ name, x, y, colour, symbol, size, opacity }))
  layers.push(points(shown))
  return cartesian(layers, {
    figure: fig,
    aspect: 'equal',
    legend: false,
    x: { label: 'x₀', limits: [d.lower[0], d.upper[0]] },
    y: { label: 'x₁', limits: [d.lower[1], d.upper[1]] },
  })
}

/** The split criterion at the focus node: its curve over the chosen feature, and every feature's best. */
function SplitPanel({
  nodes,
  focus,
  leaf,
  names,
}: {
  nodes: readonly RecordNode[]
  focus: number | null
  leaf: boolean
  names: readonly string[]
}) {
  const t = useTokens()
  const node = focus === null ? null : nodes[focus]
  const split = node && !leaf && node.split ? node.split : null
  const curve = useMemo(() => {
    if (!node || !split) return null
    const c = node.candidates.filter((k) => k.feature === split.feature).sort((a, b) => a.threshold - b.threshold)
    return { x: c.map((k) => k.threshold), y: c.map((k) => k.decrease) }
  }, [node, split])
  const best = useMemo(() => (node ? bestPerFeature(node) : []), [node])
  const buildCurve = useCallback(
    (fig: Figure) => {
      if (!curve || !split) return cartesian([], { figure: fig })
      const top = Math.max(...curve.y, 1e-9)
      const chosen = best[split.feature]?.decrease ?? 0
      return cartesian(
        [
          lines([
            { name: `decrease on ${FEATURES[split.feature]}`, x: curve.x, y: curve.y, colour: slot(t, 0) },
            {
              name: 'threshold',
              x: [split.threshold, split.threshold],
              y: [0, top * 1.05],
              colour: t.fg,
              dash: 'dashed',
            },
          ]),
          points([
            {
              name: 'chosen',
              x: [split.threshold],
              y: [chosen],
              colour: t.fg,
              size: 9,
              labels: [`t = ${f3(split.threshold)}`],
              labelPosition: 'top',
            },
          ]),
        ],
        {
          figure: fig,
          legend: false,
          x: { label: `threshold on ${FEATURES[split.feature]}` },
          y: { label: 'impurity decrease', limits: [0, top * 1.1] },
        },
      )
    },
    [curve, split, best, t],
  )
  const buildBest = useCallback(
    (fig: Figure) => {
      if (!split) return cartesian([], { figure: fig })
      const valid = best.filter((b) => Number.isFinite(b.decrease))
      const bar = (b: (typeof best)[number]) => [b.feature - 0.3, b.feature + 0.3]
      const chosen = valid.filter((b) => b.feature === split.feature)
      const others = valid.filter((b) => b.feature !== split.feature)
      return cartesian(
        [
          histogram(
            chosen.map((b) => b.feature),
            {
              name: 'chosen',
              bins: chosen.flatMap(bar),
              weights: chosen.map((b) => b.decrease),
              colour: slot(t, 0),
              opacity: 0.9,
            },
          ),
          ...(others.length
            ? [
                histogram(
                  others.map((b) => b.feature),
                  {
                    name: 'best of the others',
                    bins: others.flatMap(bar),
                    weights: others.map((b) => b.decrease),
                    colour: t.muted,
                    opacity: 0.7,
                  },
                ),
              ]
            : []),
        ],
        {
          figure: fig,
          legend: false,
          x: {
            label: 'feature',
            limits: [-0.6, 1.6],
            ticks: { interval: 1 },
            format: (v: number) => FEATURES[Math.round(v)] ?? '',
          },
          y: { label: 'best decrease', limits: [0, Math.max(1e-9, ...valid.map((b) => b.decrease)) * 1.15] },
        },
      )
    },
    [best, split, t],
  )
  const buildCounts = useCallback(
    (fig: Figure) => {
      if (!node) return cartesian([], { figure: fig })
      return cartesian(
        node.value.map((v, c) =>
          histogram([c], {
            name: names[c] ?? `class ${c}`,
            bins: [c - 0.35, c + 0.35],
            weights: [v],
            colour: slot(t, c),
            opacity: 0.85,
          }),
        ),
        {
          figure: fig,
          legend: false,
          x: {
            label: 'class',
            limits: [-0.6, node.value.length - 0.4],
            ticks: { interval: 1 },
            format: (v: number) => names[Math.round(v)] ?? '',
          },
          y: { label: 'rows', limits: [0, Math.max(1, ...node.value) * 1.15] },
        },
      )
    },
    [node, names, t],
  )
  if (!node)
    return (
      <div className="flex h-full items-center justify-center text-sm opacity-70">Pick a node or a query point.</div>
    )
  if (split)
    return (
      <div className="grid grid-cols-1 gap-2 sm:grid-cols-[2.2fr_1fr]">
        <ResponsiveChart aspect={1.4} build={buildCurve} />
        <ResponsiveChart aspect={0.8} build={buildBest} />
      </div>
    )
  return <ResponsiveChart aspect={1.4} build={buildCounts} />
}

function nodeReadouts(
  nodes: readonly RecordNode[],
  tree: FittedTree,
  focus: number | null,
  leaf: boolean,
  path: boolean,
  criterion: string,
  names: readonly string[],
) {
  if (focus === null) return []
  const n = nodes[focus]
  const c = argmax(n.value)
  return [
    { label: 'node', value: `${focus} (depth ${n.depth})` },
    { label: 'rows', value: String(n.samples) },
    { label: 'class counts', value: n.value.map((v) => f3(v)).join(' / ') },
    { label: `impurity (${criterion})`, value: f3(n.impurity) },
    {
      label: 'rule',
      value:
        !leaf && isInternal(tree, focus) ? `${FEATURES[tree.feature[focus]]} ≤ ${f3(tree.threshold[focus])}` : 'leaf',
    },
    ...(path ? [{ label: 'prediction', value: `${names[c] ?? c} (${f3(share(n.value, c))})` }] : []),
  ]
}

/** The selection's focus: a query point's leaf, a picked node, or the fallback (the step's node). */
function focusOf(tree: FittedTree, m: Moment, sel: Selection, fallback: number | null) {
  const path = sel.pick === 'point' ? pathAt(tree, m, [sel.qx, sel.qy]) : null
  const chosen = sel.pick === 'node' && sel.node < tree.feature.length && m.shown(sel.node) ? sel.node : null
  const focus = path ? path[path.length - 1] : (chosen ?? fallback)
  return { path, chosen, focus }
}

function chainTo(nodes: readonly RecordNode[], v: number | null): number[] {
  const out: number[] = []
  for (let u: number | null = v; u !== null && u >= 0; u = nodes[u]?.parent ?? null) out.unshift(u)
  return out
}

/** The chart grid shared by both figures: the scatter (with the query handle) and the split panel. */
function useSelection(lower: readonly number[], upper: readonly number[]) {
  const [sel, setSel] = useState<Selection>({
    pick: 'none',
    node: 0,
    qx: (lower[0] + upper[0]) / 2,
    qy: (lower[1] + upper[1]) / 2,
  })
  const pickNode = useCallback(
    (v: number) =>
      setSel((s) => (s.pick === 'node' && s.node === v ? { ...s, pick: 'none' } : { ...s, pick: 'node', node: v })),
    [],
  )
  return { sel, setSel, pickNode }
}

function SelectionControls({
  sel,
  setSel,
  outlines,
  setOutlines,
}: {
  sel: Selection
  setSel: (s: Selection) => void
  outlines: boolean
  setOutlines: (v: boolean) => void
}) {
  return (
    <ControlPanel title="3 · select" columns={2}>
      <Select label="selection" value={sel.pick} options={PICKS} onChange={(p) => setSel({ ...sel, pick: p })} />
      <Toggle label="leaf outlines" value={outlines} onChange={setOutlines} />
    </ControlPanel>
  )
}

function QueryOverlay({ sel, setSel }: { sel: Selection; setSel: (s: Selection) => void }) {
  return (
    <DraggablePoints
      points={sel.pick === 'point' ? [[sel.qx, sel.qy]] : []}
      place
      max={1}
      labels={['query']}
      onChange={(p) => {
        const q = p[0]
        if (q) setSel({ ...sel, pick: 'point', qx: q[0], qy: q[1] })
      }}
    />
  )
}

const errorOf = (y: readonly number[], pred: ArrayLike<number>) =>
  1 - accuracyScore([...y], Array.from(pred)).estimate.value

// ── Figure 1: grow and inspect ───────────────────────────────────────────────────────────────────────────────────

const ORDERS: { value: Growth; label: string }[] = [
  { value: 'depth', label: 'depth-first' },
  { value: 'breadth', label: 'breadth-first' },
  { value: 'best', label: 'best-first' },
]
const CRITERIA: { value: Criterion; label: string }[] = [
  { value: 'gini', label: 'Gini' },
  { value: 'entropy', label: 'entropy' },
]

function GrowFigure() {
  const t = useTokens()
  const { values, set } = useParams({
    dataset: 'moons' as SetName,
    noise: 0.1,
    criterion: 'gini' as Criterion,
    order: 'depth' as Growth,
    depth: 6,
    minLeaf: 3,
    maxLeaves: 0,
    outlines: true as boolean,
  })
  const { dataset, noise, criterion, order, depth, minLeaf, maxLeaves, outlines } = values
  const data = useMemo(() => makeData(dataset, noise), [dataset, noise])
  const hyper: Hyper = useMemo(
    () => ({ criterion, growth: order, maxDepth: depth, minSamplesLeaf: minLeaf, maxLeaves }),
    [criterion, order, depth, minLeaf, maxLeaves],
  )
  const grown = useMemo(() => grow(data, hyper), [data, hyper])
  const { tree, nodes, decided } = grown
  const pb = usePlayback(decided, { fps: 4 })
  const { pause, seek } = pb
  useEffect(() => {
    pause()
    seek(0)
  }, [grown, pause, seek])
  // Step k has decided nodes 0 … k − 1 (final ids are the order of decision); node k − 1 is this step's.
  const k = Math.min(pb.frame, decided - 1) + 1
  const current = k - 1
  const moment: Moment = useMemo(() => {
    const parent = (v: number) => nodes[v]?.parent ?? null
    const shown = (v: number) => v === 0 || v < k || (parent(v) ?? Infinity) < k
    return { shown, leafNow: tree.feature.map((_, v) => (v < k && isInternal(tree, v) ? 0 : 1)) }
  }, [tree, nodes, k])
  const { sel, setSel, pickNode } = useSelection(data.lower, data.upper)
  const { path, chosen, focus } = focusOf(tree, moment, sel, current)
  const chain = useMemo(() => chainTo(nodes, path ? path[path.length - 1] : focus), [nodes, path, focus])
  const wrong = useMemo(() => {
    const pred = toFlat(predictTree(collapseTree(tree, moment.leafNow), data.x))
    return data.labels.map((y, i) => (pred[i] === y ? 0 : 1))
  }, [tree, moment, data])
  const why = (v: number) => (moment.leafNow[v] === 1 ? stopReason(nodes[v], hyper, v >= decided) : null)
  const band =
    path !== null
      ? pathText(tree, nodes, path, data.names)
      : chosen !== null
        ? explainNode(nodes, chosen, data.names, why(chosen))
        : `step ${k}: ${explainNode(nodes, current, data.names, isInternal(tree, current) ? null : stopReason(nodes[current], hyper, false))}`
  const view = useMemo(
    () =>
      treeStructure(t, tree, data.names, moment, {
        active: new Set(chosen === null && !path ? [current] : []),
        selected: chosen,
        path: path ?? [],
      }),
    [t, tree, data.names, moment, chosen, path, current],
  )
  const focusLeaf = focus !== null && moment.leafNow[focus] === 1
  const build = useCallback(
    (fig: Figure) =>
      scatterChart(
        t,
        fig,
        data,
        tree,
        moment,
        focus,
        chain,
        wrong,
        outlines,
        focus === null ? null : (nodes[focus].rows ?? null),
      ),
    [t, data, tree, moment, focus, chain, wrong, outlines, nodes],
  )
  const leavesFinal = tree.left.filter((l) => l < 0).length
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Growing a tree, and reading it"
      purpose="Each step decides one node: the grower searches every threshold of every feature and splits on the largest impurity decrease, or the node stops as a leaf."
      playback={pb}
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · data" columns={2}>
            <Select label="dataset" value={dataset} options={SET_OPTIONS} onChange={(v) => set({ dataset: v })} />
            <NumberField
              label="label noise"
              value={noise}
              onChange={(v) => set({ noise: v })}
              min={0}
              max={0.4}
              step={0.01}
              ladder={[0, 0.05, 0.1, 0.2]}
            />
          </ControlPanel>
          <ControlPanel title="2 · tree" columns={5}>
            <Choice label="impurity" value={criterion} options={CRITERIA} onChange={(v) => set({ criterion: v })} />
            <Select label="expansion order" value={order} options={ORDERS} onChange={(v) => set({ order: v })} />
            <NumberField
              label="maximum depth"
              value={depth}
              onChange={(v) => set({ depth: v })}
              min={1}
              max={12}
              integer
            />
            <NumberField
              label="min samples per leaf"
              value={minLeaf}
              onChange={(v) => set({ minLeaf: v })}
              min={1}
              max={20}
              integer
            />
            <NumberField
              label="leaf budget (0 = none)"
              value={maxLeaves}
              onChange={(v) => set({ maxLeaves: v })}
              min={0}
              max={64}
              integer
              ladder={[0, 4, 8, 16, 32]}
            />
          </ControlPanel>
          <SelectionControls sel={sel} setSel={setSel} outlines={outlines} setOutlines={(v) => set({ outlines: v })} />
          <Player controller={pb} stamp={(f) => `node ${Math.min(f, decided - 1) + 1} of ${decided}`} />
        </div>
      }
      readouts={[
        { label: 'nodes decided', value: `${k} of ${decided}` },
        { label: 'leaves (final)', value: String(leavesFinal) },
        ...nodeReadouts(nodes, tree, focus, focusLeaf, path !== null, criterion, data.names),
      ]}
      caption="Play the growth one node at a time; the line above the charts explains the step: every feature's best threshold and its decrease, the largest taken, or why a node stops. Points keep their true class's colour: circles are classified correctly by the tree at this step and squares wrongly. Click a node of the tree to see its region (the intersection of its ancestors' half-spaces, outlined) and its split criterion; click it again to unpin. Click the scatter to drop a query point, then drag it to follow its decision path. Without a leaf budget every expansion order ends in the same tree, since each split depends only on its own node's rows; with a budget the grower runs best-first, spending it on the splits that decrease impurity most."
    >
      <div className="flex flex-col gap-3">
        <p className="text-[15px] leading-snug">{band}</p>
        <StructureView
          structure={view}
          layout="tree"
          frame={false}
          zoomControls={false}
          onNodeClick={(n) => pickNode(Number(n.id))}
        />
        <div className="grid grid-cols-1 gap-3 md:grid-cols-[1.2fr_1.4fr]">
          <ResponsiveChart aspect={1} build={build} overlay={<QueryOverlay sel={sel} setSel={setSel} />} />
          <SplitPanel nodes={nodes} focus={focus} leaf={focusLeaf} names={data.names} />
        </div>
      </div>
    </FigureFrame>
  )
}

/** A query point's decision path as text: each test and its outcome, then the leaf. */
function pathText(
  tree: FittedTree,
  nodes: readonly RecordNode[],
  path: readonly number[],
  names: readonly string[],
): string {
  const tests = path.slice(0, -1).map((v, i) => {
    const left = path[i + 1] === tree.left[v]
    return `${FEATURES[tree.feature[v]]} ≤ ${f3(tree.threshold[v])}? ${left ? 'yes → left' : 'no → right'}`
  })
  const leaf = path[path.length - 1]
  const c = argmax(nodes[leaf].value)
  return `${tests.length ? tests.join(' · ') + ' · ' : ''}leaf ${leaf}: ${names[c] ?? c} (share ${f3(share(nodes[leaf].value, c))})`
}

// ── Figure 2: prune ──────────────────────────────────────────────────────────────────────────────────────────────

function PruneFigure() {
  const t = useTokens()
  const { values, set } = useParams({
    dataset: 'moons' as SetName,
    noise: 0.1,
    criterion: 'gini' as Criterion,
    outlines: true as boolean,
  })
  const { dataset, noise, criterion, outlines } = values
  const data = useMemo(() => makeData(dataset, noise), [dataset, noise])
  const hyper: Hyper = useMemo(
    () => ({ criterion, growth: 'depth', maxDepth: 1000, minSamplesLeaf: 1, maxLeaves: 0 }),
    [criterion],
  )
  const grown = useMemo(() => grow(data, hyper), [data, hyper])
  const { tree, nodes } = grown
  // The cost-complexity path one weakest link at a time: step s has cut s links.
  const steps = useMemo(
    () => Array.from(iterate(weakestLinkAlgorithm(tree), { maxSteps: tree.feature.length + 1 }), (s) => s.state),
    [tree],
  )
  const last = steps.length - 1
  const path = steps[last]
  const errors = useMemo(() => {
    const train: number[] = []
    const valid: number[] = []
    for (const s of steps) {
      const pruned = collapseTree(tree, s.leaf)
      train.push(errorOf(data.labels, toFlat(predictTree(pruned, data.x))))
      valid.push(errorOf(data.vy, toFlat(predictTree(pruned, data.vx))))
    }
    let best = 0
    valid.forEach((e, s) => {
      if (e < valid[best] - 1e-12) best = s
    })
    return { train, valid, best }
  }, [steps, tree, data])
  const pb = usePlayback(last + 1, { fps: 3 })
  const { pause, seek } = pb
  useEffect(() => {
    pause()
    seek(0)
  }, [steps, pause, seek])
  const k = Math.min(pb.frame, last)
  const state = steps[k]
  const next = k < last ? steps[k + 1].pruned : null
  const moment: Moment = useMemo(
    () => ({
      shown: (v: number) => state.inSubtree[v] === 1,
      leafNow: tree.feature.map((_, v) => (state.leaf[v] ? 1 : 0)),
    }),
    [state, tree],
  )
  const nextSubtree = useMemo(() => {
    const out = new Set<number>()
    if (next === null) return out
    const stack = [next]
    while (stack.length) {
      const v = stack.pop() ?? 0
      out.add(v)
      if (moment.leafNow[v] !== 1 && isInternal(tree, v)) stack.push(tree.left[v], tree.right[v])
    }
    return out
  }, [next, tree, moment])
  const { sel, setSel, pickNode } = useSelection(data.lower, data.upper)
  const { path: qpath, chosen, focus } = focusOf(tree, moment, sel, next)
  const chain = useMemo(() => chainTo(nodes, qpath ? qpath[qpath.length - 1] : focus), [nodes, qpath, focus])
  const wrong = useMemo(() => {
    const pred = toFlat(predictTree(collapseTree(tree, moment.leafNow), data.x))
    return data.labels.map((y, i) => (pred[i] === y ? 0 : 1))
  }, [tree, moment, data])
  const alphas = path.alphas
  const top = (alphas[Math.max(last - 1, 1)] || alphas[last] || 0.1) * 1.15
  const curves = useMemo(() => {
    const x = alphas.flatMap((a, s) => [a, s < last ? alphas[s + 1] : top])
    const hold = (ys: number[]) => ys.flatMap((e) => [e, e])
    return { x, train: hold(errors.train), valid: hold(errors.valid) }
  }, [alphas, last, top, errors])
  const alpha = alphas[k] ?? 0
  const onAlpha = (a: number) =>
    seek(
      Math.max(
        0,
        alphas.findLastIndex((b) => b <= a + 1e-12),
      ),
    )
  const view = useMemo(
    () =>
      treeStructure(t, tree, data.names, moment, {
        active: chosen === null && !qpath ? nextSubtree : new Set<number>(),
        selected: chosen,
        path: qpath ?? [],
      }),
    [t, tree, data.names, moment, chosen, qpath, nextSubtree],
  )
  const focusLeaf = focus !== null && moment.leafNow[focus] === 1
  const leavesIn = (v: number) =>
    [...nextSubtree].filter((u) => u !== v && (moment.leafNow[u] === 1 || !isInternal(tree, u))).length
  const band =
    qpath !== null
      ? pathText(tree, nodes, qpath, data.names)
      : chosen !== null
        ? explainNode(
            nodes,
            chosen,
            data.names,
            focusLeaf ? 'pruning cut its subtree, or it was a leaf of the full tree' : null,
          )
        : next !== null
          ? `step ${k}: next, at α = ${f3(alphas[k + 1])}, the weakest link is node ${next}: collapsing its ${leavesIn(next)} leaves into one costs the least training impurity per leaf removed.`
          : `step ${k}: the tree is pruned to its root.`
  const build = useCallback(
    (fig: Figure) =>
      scatterChart(
        t,
        fig,
        data,
        tree,
        moment,
        focus,
        chain,
        wrong,
        outlines,
        focus === null ? null : (nodes[focus].rows ?? null),
      ),
    [t, data, tree, moment, focus, chain, wrong, outlines, nodes],
  )
  const buildErrors = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'training error', x: curves.x, y: curves.train, colour: t.muted },
            { name: 'validation error', x: curves.x, y: curves.valid, colour: slot(t, 0), width: 2.5 },
          ]),
          points([
            {
              name: 'best',
              x: [alphas[errors.best]],
              y: [errors.valid[errors.best]],
              colour: slot(t, 0),
              size: 9,
              labels: ['best'],
              labelPosition: 'top',
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'α', limits: [0, top] },
          y: { label: 'error rate', limits: [0, Math.max(...errors.valid, ...errors.train, 0.05) * 1.15] },
        },
      ),
    [curves, alphas, errors, top, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Pruning it back"
      purpose="Cost-complexity pruning cuts the weakest link at each step (the subtree that buys least impurity per leaf), and validation error says where to stop."
      playback={pb}
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · data" columns={3}>
            <Select label="dataset" value={dataset} options={SET_OPTIONS} onChange={(v) => set({ dataset: v })} />
            <NumberField
              label="label noise"
              value={noise}
              onChange={(v) => set({ noise: v })}
              min={0}
              max={0.4}
              step={0.01}
              ladder={[0, 0.05, 0.1, 0.2]}
            />
            <Choice label="impurity" value={criterion} options={CRITERIA} onChange={(v) => set({ criterion: v })} />
          </ControlPanel>
          <SelectionControls sel={sel} setSel={setSel} outlines={outlines} setOutlines={(v) => set({ outlines: v })} />
          <Player controller={pb} stamp={(f) => `cut ${Math.min(f, last)} (α ${f3(alphas[Math.min(f, last)] ?? 0)})`} />
        </div>
      }
      readouts={[
        { label: 'α', value: f3(alpha) },
        { label: 'leaves', value: String(path.leaves[k] ?? '—') },
        { label: 'full tree leaves', value: String(path.leaves[0] ?? '—') },
        { label: 'training error', value: f3(errors.train[k]) },
        { label: 'validation error', value: f3(errors.valid[k]) },
        { label: 'best α (validation)', value: `${f3(alphas[errors.best])} (${path.leaves[errors.best]} leaves)` },
        ...nodeReadouts(nodes, tree, focus, focusLeaf, qpath !== null, criterion, data.names),
      ]}
      caption="Step 0 is the fully grown tree, which fits the noisy labels: training error 0. Each step collapses the highlighted subtree into a leaf (dashed, marked cut); drag the α line or play. Training error rises with every cut, while validation error (a second draw of the same generator) first falls: the marked α is the best on held-out data. Circles and squares mark the training points the pruned tree gets right and wrong. Pick a node or a query point as above."
    >
      <div className="flex flex-col gap-3">
        <p className="text-[15px] leading-snug">{band}</p>
        <StructureView
          structure={view}
          layout="tree"
          frame={false}
          zoomControls={false}
          onNodeClick={(n) => pickNode(Number(n.id))}
        />
        <div className="grid grid-cols-1 gap-3 md:grid-cols-3">
          <ResponsiveChart aspect={1} build={build} overlay={<QueryOverlay sel={sel} setSel={setSel} />} />
          <ResponsiveChart
            aspect={1}
            build={buildErrors}
            overlay={
              <DraggableLine axis="x" value={alpha} onChange={onAlpha} min={0} max={top} label={`α = ${f3(alpha)}`} />
            }
          />
          <SplitPanel nodes={nodes} focus={focus} leaf={focusLeaf} names={data.names} />
        </div>
      </div>
    </FigureFrame>
  )
}

/** The showcase: grow (and inspect), then prune. */
export function DecisionTreeShowcase() {
  return (
    <>
      <GrowFigure />
      <PruneFigure />
    </>
  )
}
