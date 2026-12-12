import { useMemo, useState } from 'react'
import { digraph, topologicalSort } from 'omai-engine/graph'
import { structure, type StructureEdge, type StructureNode } from 'omai-engine/scene'
import { Choice, FigureFrame, NumberField, Player, Toggle, usePlayback, StructureView } from 'omai-render/react'
import { Section } from './Section'

/** Latent Dirichlet allocation in plate notation: documents d hold word positions n; topics k have their own plate. */
const LDA = structure(
  'bayes-net',
  [
    { id: 'alpha', label: '$\\alpha$', role: 'parameter', position: [0, 160] },
    { id: 'theta', label: '$\\boldsymbol{\\theta}_d$', role: 'latent', group: 'D', position: [110, 160] },
    { id: 'z', label: '$z_{dn}$', role: 'latent', group: 'N', position: [225, 160] },
    { id: 'w', label: '$w_{dn}$', role: 'observed', group: 'N', position: [340, 160] },
    { id: 'phi', label: '$\\boldsymbol{\\phi}_k$', role: 'latent', group: 'K', position: [340, 30] },
    { id: 'beta', label: '$\\beta$', role: 'parameter', position: [470, 30] },
  ],
  [
    { from: 'alpha', to: 'theta', directed: true },
    { from: 'theta', to: 'z', directed: true },
    { from: 'z', to: 'w', directed: true },
    { from: 'phi', to: 'w', directed: true },
    { from: 'beta', to: 'phi', directed: true },
  ],
  {
    groups: [
      { id: 'D', label: 'D', kind: 'plate' },
      { id: 'N', label: '$N_d$', kind: 'plate', parent: 'D' },
      { id: 'K', label: 'K', kind: 'plate' },
    ],
  },
)

/** The plate model, placed by hand. */
function PlateFigure() {
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Plate notation: latent Dirichlet allocation"
      purpose="A Bayesian network with nested plates: documents D hold word positions N_d; topics K have their own plate."
      caption="A structure of type bayes-net drawn by StructureView with the manual layout: variables at hand-set positions, directed links, plates drawn around their members (N_d nested in D). The shaded node is observed; the small nodes are fixed parameters."
    >
      <StructureView structure={LDA} layout="manual" />
    </FigureFrame>
  )
}

type Variable = 'x1' | 'x2' | 'x3'

/**
 * A chain of three variables as a factor graph, p(x₁, x₂, x₃) ∝ φ₁(x₁) ψ₁₂(x₁, x₂) ψ₂₃(x₂, x₃): unary factor above,
 * pair factors between the variables, undirected links.
 */
const CHAIN = structure(
  'factor-graph',
  [
    { id: 'phi1', label: '$\\phi_1$', role: 'factor', position: [0, 0] },
    { id: 'x1', label: '$x_1$', role: 'latent', position: [0, 90] },
    { id: 'psi12', label: '$\\psi_{12}$', role: 'factor', position: [100, 90] },
    { id: 'x2', label: '$x_2$', role: 'latent', position: [200, 90] },
    { id: 'psi23', label: '$\\psi_{23}$', role: 'factor', position: [300, 90] },
    { id: 'x3', label: '$x_3$', role: 'latent', position: [400, 90] },
  ],
  [
    { from: 'phi1', to: 'x1', directed: false },
    { from: 'x1', to: 'psi12', directed: false },
    { from: 'psi12', to: 'x2', directed: false },
    { from: 'x2', to: 'psi23', directed: false },
    { from: 'psi23', to: 'x3', directed: false },
  ],
)

/** The factors each variable of the chain touches. */
const TOUCHING: Record<Variable, string[]> = { x1: ['phi1', 'psi12'], x2: ['psi12', 'psi23'], x3: ['psi23'] }
const isVariable = (id: string): id is Variable => id in TOUCHING

/** A factor graph with a variable to condition on: it and its neighbouring factors are active. */
function FactorGraphFigure() {
  const [target, setTarget] = useState<Variable>('x2')
  const overlay = useMemo(() => {
    const on = new Set<string>([target, ...TOUCHING[target]])
    return {
      active: [...on],
      edges: CHAIN.edges.filter((e) => on.has(e.from) && on.has(e.to)).map(({ from, to }) => ({ from, to })),
    }
  }, [target])
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A factor graph: the factors touching a variable"
      purpose="Pick a variable: it and the factors it touches light up; its full conditional is their product."
      controls={<Choice label="variable" value={target} onChange={setTarget} options={['x1', 'x2', 'x3'] as const} />}
      caption="Pick a variable, or click one: it and the factors it touches take the active state of the overlay, as do the links between them."
    >
      <StructureView
        structure={CHAIN}
        layout="manual"
        overlay={overlay}
        onNodeClick={(n) => {
          if (isVariable(n.id)) setTarget(n.id)
        }}
      />
    </FigureFrame>
  )
}

/** A small DAG given as data, in a deliberately scrambled order, placed by the layered layout. */
const DAG: [string, string][] = [
  ['x', 'h1'],
  ['y', 'loss'],
  ['h2', 'out'],
  ['x', 'h2'],
  ['w1', 'h1'],
  ['h1', 'h3'],
  ['w2', 'h2'],
  ['h2', 'h3'],
  ['h3', 'out'],
  ['out', 'loss'],
  ['w3', 'h3'],
  ['h1', 'out'],
]
const DAG_NODES = ['loss', 'h3', 'x', 'out', 'w2', 'h1', 'y', 'w3', 'h2', 'w1']
/** The DAG's nodes in topological order (omai-engine's topologicalSort), for stepping through it. */
const ORDER = topologicalSort(digraph(DAG, { nodes: DAG_NODES })).map((i) => DAG_NODES[i] ?? '')
const RANK = new Map(ORDER.map((n, i) => [n, i]))

function LayeredFigure() {
  const [direction, setDirection] = useState<'right' | 'down'>('right')
  const [reverse, setReverse] = useState(false)
  const pb = usePlayback(ORDER.length + 1, { fps: 60 })
  const step = pb.frame
  const dag = useMemo(() => {
    const visited = (id: string) => (RANK.get(id) ?? 0) < step
    const nodes: StructureNode[] = DAG_NODES.map((id) => ({
      id,
      label: `$${id.replace(/(\d)/, '_$1')}$`,
      role: id.startsWith('w') ? 'parameter' : 'operation',
      look: { shape: id.startsWith('w') ? 'rect' : 'circle', ...(visited(id) ? {} : { opacity: 0.35 }) },
      note: `#${(RANK.get(id) ?? 0) + 1}`,
    }))
    const edges: StructureEdge[] = DAG.map(([from, to]) => ({
      ...(reverse ? { from: to, to: from } : { from, to }),
      directed: true,
      ...(visited(to) ? {} : { look: { opacity: 0.35 } }),
    }))
    return structure('computation-graph', nodes, edges, { direction })
  }, [direction, reverse, step])
  const current = ORDER[step - 1]
  const overlay = useMemo(() => {
    if (current === undefined) return { active: [] }
    const into = DAG.filter(([, to]) => to === current).map(([from, to]) =>
      reverse ? { from: to, to: from } : { from, to },
    )
    return { active: [current], edges: into }
  }, [current, reverse])
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Layered layout of a graph given as data"
      purpose="A computation DAG listed in scrambled order with no positions, placed in columns by the layered layout and visited in topological order."
      playback={pb}
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap items-end gap-3">
            <Choice label="direction" value={direction} onChange={setDirection} options={['right', 'down'] as const} />
            <Toggle label="reverse the arrows" value={reverse} onChange={setReverse} />
          </div>
          <Player controller={pb} stamp={(f) => (f === 0 ? 'none visited' : `visit ${f}: ${ORDER[f - 1] ?? ''}`)} />
        </div>
      }
      caption="The nodes are listed in a scrambled order and given no positions. The layered layout puts each in the column of its topological depth and orders the columns to cut crossings; edges spanning several columns bend through the ranks they cross. The player visits the nodes in topological order (omai-engine's topologicalSort, the order noted under each node): visited nodes are drawn solid, the current one and its incoming edges active, the rest faded. Reversing the arrows swaps each edge's ends."
    >
      <StructureView structure={dag} layout="layered" direction={direction} overlay={overlay} />
    </FigureFrame>
  )
}

// ── Trees ────────────────────────────────────────────────────────────────────────────────────────────────────────────

type Tree = { label: string; children: Tree[]; height?: number }
type Flat = { nodes: StructureNode[]; edges: StructureEdge[]; parent: Map<string, string>; size: Map<string, number> }

/** A nested tree as nodes and parent-to-child edges, ids by path ('0', '0.1', ...), with subtree sizes. */
function flatten(root: Tree): Flat {
  const out: Flat = { nodes: [], edges: [], parent: new Map(), size: new Map() }
  const visit = (t: Tree, id: string): number => {
    out.nodes.push({ id, label: t.label, role: t.children.length > 0 ? 'internal' : 'leaf' })
    let n = 1
    t.children.forEach((c, i) => {
      const cid = `${id}.${i}`
      out.edges.push({ from: id, to: cid, directed: false })
      out.parent.set(cid, id)
      n += visit(c, cid)
    })
    out.size.set(id, n)
    return n
  }
  visit(root, '0')
  return out
}

/** A binary search tree of keys inserted as 50, 30, 20, 10, 25, 40, 35, 45, 70, 80, 90, 85, 5, 2: lopsided on purpose. */
const BST: Tree = (() => {
  const keys = [50, 30, 20, 10, 25, 40, 35, 45, 70, 80, 90, 85, 5, 2]
  type Node = { key: number; left?: Node; right?: Node }
  const root: Node = { key: keys[0] ?? 0 }
  for (const k of keys.slice(1)) {
    let n = root
    for (;;) {
      const side = k < n.key ? 'left' : 'right'
      const next = n[side]
      if (next === undefined) {
        n[side] = { key: k }
        break
      }
      n = next
    }
  }
  // A lone child keeps its side: the missing sibling is an invisible placeholder (label '').
  const toTree = (n: Node | undefined): Tree =>
    n === undefined
      ? { label: '', children: [] }
      : {
          label: String(n.key),
          children: n.left === undefined && n.right === undefined ? [] : [toTree(n.left), toTree(n.right)],
        }
  return toTree(root)
})()

/** A wide n-ary tree: 3 to 6 children per node for three levels (fixed, not random). */
const WIDE: Tree = (() => {
  const make = (p: number, i: number, level: number): Tree => {
    const kids = level === 3 ? 0 : level === 2 ? (i % 3 === 0 ? 3 : 0) : 3 + ((p + i) % 4)
    return { label: '', children: Array.from({ length: kids }, (_, k) => make(p * 7 + i + 1, k, level + 1)) }
  }
  return make(0, 0, 0)
})()

/** A small dendrogram: six points merged at increasing distances (hand-set heights). */
const DENDROGRAM: Tree = {
  label: '',
  height: 4.2,
  children: [
    {
      label: '',
      height: 1.6,
      children: [
        { label: '$x_1$', height: 0, children: [] },
        {
          label: '',
          height: 0.7,
          children: [
            { label: '$x_2$', height: 0, children: [] },
            { label: '$x_3$', height: 0, children: [] },
          ],
        },
      ],
    },
    {
      label: '',
      height: 2.5,
      children: [
        {
          label: '',
          height: 0.4,
          children: [
            { label: '$x_4$', height: 0, children: [] },
            { label: '$x_5$', height: 0, children: [] },
          ],
        },
        { label: '$x_6$', height: 0, children: [] },
      ],
    },
  ],
}

/** The dendrogram placed by hand: leaves evenly along the bottom, a parent over its children's mean, y by height. */
function dendrogramPositions(root: Tree, orientation: 'down' | 'right'): Map<string, [number, number]> {
  const at = new Map<string, [number, number]>()
  let leaf = 0
  const top = root.height ?? 0
  const place = (t: Tree, id: string): number => {
    const across = t.children.length === 0 ? 70 * leaf++ : 0
    const xs = t.children.map((c, i) => place(c, `${id}.${i}`))
    const x = t.children.length === 0 ? across : xs.reduce((a, b) => a + b, 0) / xs.length
    const depth = (top - (t.height ?? 0)) * 45
    at.set(id, orientation === 'down' ? [x, depth] : [depth, x])
    return x
  }
  place(root, '0')
  return at
}

type TreeKind = 'unbalanced binary' | 'wide n-ary' | 'dendrogram'
const TREES: Record<TreeKind, Tree> = { 'unbalanced binary': BST, 'wide n-ary': WIDE, dendrogram: DENDROGRAM }
const TREE_TITLE: Record<TreeKind, string> = {
  'unbalanced binary': 'Tidy layout of an unbalanced binary search tree',
  'wide n-ary': 'Tidy layout of a wide tree, with collapsing',
  dendrogram: 'A dendrogram: nodes placed by merge height',
}
const TREE_CAPTION: Record<TreeKind, string> = {
  'unbalanced binary':
    'Keys inserted as 50, 30, 20, 10, 25, 40, 35, 45, 70, 80, 90, 85, 5, 2. The tree layout centres each parent over its children; a lone child keeps its side (5 left of 10, 80 right of 70) through an invisible placeholder sibling. Click a node to light its path to the root.',
  'wide n-ary':
    'Three to six children per node. Click an internal node to collapse or expand it: a collapsed node is dashed and notes how many nodes it hides.',
  dendrogram:
    'Each node is placed by its height (a merge distance) instead of its depth, with elbow edges, as a hierarchical clustering draws its merges (the manual layout with orthogonal routes).',
}

function TreeLayoutFigure({ which }: { which: TreeKind }) {
  const [orientation, setOrientation] = useState<'down' | 'right'>('down')
  const [gap, setGap] = useState(28)
  const [selected, setSelected] = useState<string | null>(null)
  const [collapsed, setCollapsed] = useState<ReadonlySet<string>>(() => new Set(which === 'wide n-ary' ? ['0.3'] : []))
  const flat = useMemo(() => flatten(TREES[which]), [which])
  const tree = useMemo(() => {
    const hidden = (id: string): boolean => {
      for (let p = flat.parent.get(id); p !== undefined; p = flat.parent.get(p)) if (collapsed.has(p)) return true
      return false
    }
    const positions = which === 'dendrogram' ? dendrogramPositions(TREES[which], orientation) : undefined
    const nodes = flat.nodes
      .filter((n) => !hidden(n.id))
      .map((n): StructureNode => {
        const invisible = which === 'unbalanced binary' && n.label === ''
        const folded = collapsed.has(n.id)
        const at = positions?.get(n.id)
        return {
          ...n,
          ...(at === undefined ? {} : { position: at }),
          ...(invisible ? { look: { shape: 'none' } } : {}),
          ...(which === 'dendrogram' && n.role === 'internal' ? { look: { shape: 'dot' } } : {}),
          ...(folded ? { look: { dash: [4, 3] }, note: `+${(flat.size.get(n.id) ?? 1) - 1}` } : {}),
        }
      })
    const shown = new Set(nodes.map((n) => n.id))
    const edges = flat.edges
      .filter((e) => shown.has(e.to))
      .map((e) =>
        which === 'unbalanced binary' && nodes.find((n) => n.id === e.to)?.label === ''
          ? { ...e, look: { opacity: 0 } }
          : e,
      )
    return structure('tree', nodes, edges, { direction: orientation })
  }, [flat, collapsed, orientation, which])
  const overlay = useMemo(() => {
    if (selected === null || which !== 'unbalanced binary') return undefined
    const path: string[] = []
    for (let n: string | undefined = selected; n !== undefined; n = flat.parent.get(n)) path.push(n)
    return {
      active: path,
      edges: path.slice(0, -1).map((to) => ({ from: flat.parent.get(to) ?? '', to })),
    }
  }, [selected, which, flat])
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title={TREE_TITLE[which]}
      purpose={TREE_TITLE[which]}
      controls={
        <>
          <Choice
            label="orientation"
            value={orientation}
            onChange={setOrientation}
            options={['down', 'right'] as const}
          />
          {which !== 'dendrogram' && (
            <NumberField label="sibling gap (px)" value={gap} onChange={setGap} integer min={4} max={80} />
          )}
        </>
      }
      caption={TREE_CAPTION[which]}
    >
      <StructureView
        structure={tree}
        layout={which === 'dendrogram' ? 'manual' : 'tree'}
        direction={orientation}
        nodeSep={gap}
        {...(which === 'dendrogram' ? { route: 'orthogonal' as const } : {})}
        {...(overlay === undefined ? {} : { overlay })}
        onNodeClick={(n) => {
          if (which === 'unbalanced binary') setSelected((s) => (s === n.id ? null : n.id))
          else if (which === 'wide n-ary' && (flat.size.get(n.id) ?? 1) > 1)
            setCollapsed((c) => {
              const next = new Set(c)
              if (next.has(n.id)) next.delete(n.id)
              else next.add(n.id)
              return next
            })
        }}
      />
    </FigureFrame>
  )
}

/** The Diagrams page: omai-render's structure diagrams, exercised. */
export function DiagramsKit() {
  return (
    <div className="flex flex-col gap-10">
      <Section
        title="Hand-placed diagrams"
        description="Structures (omai-engine's scene.structure) drawn by StructureView: typed nodes at hand-set positions, plates, KaTeX labels. They scale to the figure frame."
      >
        <PlateFigure />
        <FactorGraphFigure />
      </Section>
      <Section
        title="Automatic layered layout"
        description="layout 'layered' places graphs generated from data: columns by topological depth, crossings reduced."
      >
        <LayeredFigure />
      </Section>
      <Section
        title="Tree layout"
        description="layout 'tree' draws any tree structure: parents centred over children; a dendrogram by height with the manual layout."
      >
        <TreeLayoutFigure which="unbalanced binary" />
        <TreeLayoutFigure which="wide n-ary" />
        <TreeLayoutFigure which="dendrogram" />
      </Section>
    </div>
  )
}
