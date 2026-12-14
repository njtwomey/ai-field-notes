import { useCallback, useMemo, useState } from 'react'
import { cartesian, type Curve, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  NumberField,
  Readouts,
  ResponsiveChart,
  Toggle,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { geodesic, mobiusAdd, poincareDistance } from 'omai-engine/numerics/geometry'
import { item, toFlat } from 'omai-engine/tensor'

const fmt = (v: number, digits = 3) => (Number.isFinite(v) ? formatNumber(Number(v.toPrecision(digits))) : '—')

type Point = [number, number]

/** The hyperbolic distance between two points of the Poincaré disk (curvature −1). */
const poincareDist = (u: Point, v: Point): number => item(poincareDistance(u, v))

/** Points along the geodesic from u to v: an arc of the circle through them that meets the boundary at right angles. */
function poincareGeodesic(u: Point, v: Point, steps: number): { xs: Float64Array; ys: Float64Array } {
  const flat = toFlat(geodesic(u, v, steps))
  return {
    xs: Float64Array.from({ length: steps }, (_, i) => flat[2 * i]),
    ys: Float64Array.from({ length: steps }, (_, i) => flat[2 * i + 1]),
  }
}

interface TreeNode {
  id: number
  label: string
  parent: number | null
  basePos: [number, number]
  depth: number
}

// Construct a hierarchical 3-level tree: 1 root -> 3 children -> 9 grandchildren
const RAW_TREE: TreeNode[] = (() => {
  const nodes: TreeNode[] = [{ id: 0, label: 'Root (organism)', parent: null, basePos: [0, 0], depth: 0 }]
  const cRadius = 0.55
  const gRadius = 0.85

  // Depth 1
  const categories = ['Mammal', 'Bird', 'Reptile']
  for (let i = 0; i < 3; i++) {
    const angle = (2 * Math.PI * i) / 3
    const pos: [number, number] = [cRadius * Math.cos(angle), cRadius * Math.sin(angle)]
    nodes.push({ id: nodes.length, label: categories[i], parent: 0, basePos: pos, depth: 1 })
  }

  // Depth 2
  const subcats = [
    ['Feline', 'Canine', 'Primate'],
    ['Raptor', 'Songbird', 'Waterfowl'],
    ['Serpent', 'Lizard', 'Chelonian'],
  ]

  for (let i = 0; i < 3; i++) {
    const parentId = i + 1
    const pAngle = (2 * Math.PI * i) / 3
    for (let j = 0; j < 3; j++) {
      const angle = pAngle + ((j - 1) * Math.PI) / 4.5
      const pos: [number, number] = [gRadius * Math.cos(angle), gRadius * Math.sin(angle)]
      nodes.push({
        id: nodes.length,
        label: subcats[i][j],
        parent: parentId,
        basePos: pos,
        depth: 2,
      })
    }
  }
  return nodes
})()

const DEPTH_NAMES = ['Root (depth 0)', 'Classes (depth 1)', 'Families (depth 2)']
const STEPS = 120
const BOUNDARY = {
  xs: Float64Array.from({ length: STEPS }, (_, i) => Math.cos((2 * Math.PI * i) / (STEPS - 1))),
  ys: Float64Array.from({ length: STEPS }, (_, i) => Math.sin((2 * Math.PI * i) / (STEPS - 1))),
}
const DISK: [number, number] = [-1.15, 1.15]

export function PoincareDiskExplorer() {
  const tk = useTokens()
  const [panCenter, setPanCenter] = useState<[number, number]>([0.0, 0.0])
  const [focalNodeId, setFocalNodeId] = useState(1) // default focus on 'Mammal'
  const [showGeodesics, setShowGeodesics] = useState(true)

  // Translated tree node coordinates under Möbius translation by panCenter
  const translatedNodes = useMemo(() => {
    return RAW_TREE.map((node) => {
      // Isometry: u ⊕ (-panCenter)
      const negPan: Point = [-panCenter[0], -panCenter[1]]
      const [x, y] = toFlat(mobiusAdd(node.basePos, negPan))
      const pos: Point = [x, y]
      return {
        ...node,
        pos,
      }
    })
  }, [panCenter])

  // Geodesic edges between parents and children
  const edges = useMemo(() => {
    if (!showGeodesics) return []
    const curves: { id: string; xs: Float64Array; ys: Float64Array }[] = []

    translatedNodes.forEach((node) => {
      if (node.parent !== null) {
        const parentNode = translatedNodes[node.parent]
        const geo = poincareGeodesic(parentNode.pos, node.pos, 25)
        curves.push({
          id: `${parentNode.id}-${node.id}`,
          xs: geo.xs,
          ys: geo.ys,
        })
      }
    })
    return curves
  }, [translatedNodes, showGeodesics])

  const focal = translatedNodes[focalNodeId]
  const distToOriginHyp = poincareDist([0, 0], focal.pos)
  const normEuclid = Math.sqrt(focal.pos[0] ** 2 + focal.pos[1] ** 2)

  // Sibling distance in hyperbolic vs Euclidean
  const siblingA = translatedNodes[4] // Feline
  const siblingB = translatedNodes[5] // Canine
  const siblingHypDist = poincareDist(siblingA.pos, siblingB.pos)
  const siblingEuclidDist = Math.sqrt(
    (siblingA.pos[0] - siblingB.pos[0]) ** 2 + (siblingA.pos[1] - siblingB.pos[1]) ** 2,
  )

  const build = useCallback(
    (fig: Figure) => {
      const depthColours = [tk.tab0, tk.tab1, tk.tab2]
      return cartesian(
        [
          lines([
            { name: 'boundary at infinity ($\\|u\\| = 1$)', x: BOUNDARY.xs, y: BOUNDARY.ys, colour: tk.fg },
            ...edges.map((e): Curve => ({ name: 'geodesic edge', x: e.xs, y: e.ys, colour: tk.muted, width: 1 })),
          ]),
          points(
            DEPTH_NAMES.map((name, depth) => {
              const nodes = translatedNodes.filter((n) => n.depth === depth)
              return {
                name,
                x: nodes.map((n) => n.pos[0]),
                y: nodes.map((n) => n.pos[1]),
                colour: depthColours[depth],
                size: 7,
              }
            }),
          ),
          points([{ name: `focal: ${focal.label}`, x: [focal.pos[0]], y: [focal.pos[1]], colour: tk.fg, size: 11 }]),
        ],
        {
          figure: fig,
          title: 'Poincaré disk model: tree hierarchy and geodesics',
          aspect: 'equal',
          x: { label: 'Poincaré $u_1$', limits: DISK },
          y: { label: 'Poincaré $u_2$', limits: DISK },
        },
      )
    },
    [edges, translatedNodes, focal, tk],
  )

  const groups = [
    {
      title: `focal node: ${focal.label}`,
      items: [
        { label: 'tree depth', value: String(focal.depth) },
        { label: 'hyperbolic distance to center', value: `${fmt(distToOriginHyp, 3)} units` },
        { label: 'Euclidean radius $\\|u\\|$', value: fmt(normEuclid, 4) },
        {
          label: 'metric expansion factor $2/(1 - \\|u\\|^2)$',
          value: `${fmt(2 / Math.max(1e-4, 1 - normEuclid ** 2), 2)}×`,
        },
      ],
    },
    {
      title: 'leaf separation (Feline vs Canine)',
      items: [
        { label: 'intrinsic hyperbolic distance', value: `${fmt(siblingHypDist, 3)} units` },
        { label: 'Euclidean chord length', value: fmt(siblingEuclidDist, 3) },
        {
          label: 'Euclidean crowding distortion',
          value: `${fmt((1 - siblingEuclidDist / siblingHypDist) * 100, 1)}% contracted`,
        },
      ],
    },
  ]

  return (
    <FigureFrame
      title="Hyperbolic geometry: Poincaré disk model and tree embeddings"
      purpose="Visualizes how the Poincaré disk model $\mathbb{H}^2$ equips continuous space with negative curvature, providing exponentially expanding capacity that embeds branching taxonomies and graph trees with negligible distortion compared to flat Euclidean space."
      width="fill"
      height="auto"
      controls={
        <>
          <NumberField
            label="Möbius horizontal translation"
            value={panCenter[0]}
            onChange={(x) => setPanCenter([x, panCenter[1]])}
            min={-0.65}
            max={0.65}
            step={0.05}
          />
          <NumberField
            label="Möbius vertical translation"
            value={panCenter[1]}
            onChange={(y) => setPanCenter([panCenter[0], y])}
            min={-0.65}
            max={0.65}
            step={0.05}
          />
          <Select
            label="Inspect focal node"
            value={focalNodeId}
            onChange={setFocalNodeId}
            options={RAW_TREE.map((n) => ({ value: n.id, label: `${n.label} (depth ${n.depth})` }))}
          />
          <Toggle label="Circular arc geodesics" value={showGeodesics} onChange={setShowGeodesics} />
        </>
      }
      caption="The Poincaré disk model $\mathbb{D}^2 = \{u \in \mathbb{R}^2 : \|u\| < 1\}$. The outer boundary $\|u\| = 1$ represents infinity; as points approach it, the metric tensor $g_u = 4/(1 - \|u\|^2)^2 I$ diverges, giving the disk infinite area. A three-level tree (one root, three classes and nine families, coloured by depth) is joined by circular-arc geodesics that meet the boundary at right angles. Leaf nodes look crowded near the edge in Euclidean terms but stay far apart in hyperbolic distance. The translation sliders, or dragging the ink focal node, apply a Möbius isometry $u \oplus v$: nodes moving toward the centre spread out, nodes moving toward the edge contract, and every hyperbolic distance is preserved."
    >
      <div className="mx-auto w-full max-w-xl">
        <ResponsiveChart
          square
          build={build}
          overlay={
            <DraggablePoints
              points={[focal.pos]}
              onChange={(next) => {
                const p = next[0]
                if (p === undefined) return
                const [x, y] = p
                // Adjust panCenter to move this focal node
                const r = Math.sqrt(x * x + y * y)
                if (r < 0.9) {
                  setPanCenter([Math.max(-0.65, Math.min(0.65, -x * 0.4)), Math.max(-0.65, Math.min(0.65, -y * 0.4))])
                }
              }}
              colour="var(--wb-fg, #0a0a0a)"
              labels={[`node: ${focal.label}`]}
            />
          }
        />
      </div>
      <div className="mt-3 flex flex-col gap-3">
        {groups.map((g) => (
          <div key={g.title} className="flex flex-col gap-1">
            <span className="text-xs font-medium text-muted-foreground">{g.title}</span>
            <Readouts items={g.items} />
          </div>
        ))}
      </div>
    </FigureFrame>
  )
}
