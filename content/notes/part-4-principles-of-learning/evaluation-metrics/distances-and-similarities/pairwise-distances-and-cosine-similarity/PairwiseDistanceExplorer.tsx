import { useCallback, useMemo, useState } from 'react'
import { cdist } from 'omai-engine/numerics/geometry'
import { item } from 'omai-engine/tensor'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  ControlPanel,
  DraggablePoints,
  FigureFrame,
  NumberField,
  Readouts,
  ResponsiveChart,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'

const fmt = (v: number, digits = 3) => (Number.isFinite(v) ? formatNumber(Number(v.toPrecision(digits))) : '—')

const P_OPTIONS = [
  { value: '0.5', label: '$p = 0.5$ (non-convex, sparse astroid)' },
  { value: '1.0', label: '$p = 1.0$ (Manhattan / $L_1$ diamond)' },
  { value: '1.5', label: '$p = 1.5$ (intermediate superellipse)' },
  { value: '2.0', label: '$p = 2.0$ (Euclidean / $L_2$ circle)' },
  { value: '4.0', label: '$p = 4.0$ (squircle)' },
  { value: '100', label: '$p = \\infty$ (Chebyshev / $L_\\infty$ box)' },
]
/** The option whose value names p (a select of strings, as the original). */
const optionOf = (p: number) => P_OPTIONS.find((o) => Number(o.value) === p)?.value ?? '2.0'

const CANDIDATES: [number, number][] = [
  [1.4, 0.2],
  [1.1, 1.1],
  [0.3, 1.5],
  [1.8, 1.6],
]

const CANDIDATE_NAMES = [
  'A (mostly horizontal)',
  'B (diagonal 45°)',
  'C (mostly vertical)',
  'D (same ray as B, farther)',
]
const CAND_X = CANDIDATES.map((c) => c[0])
const CAND_Y = CANDIDATES.map((c) => c[1])
const CIRCLE_X = Array.from({ length: 90 }, (_, i) => Math.cos((2 * Math.PI * i) / 89))
const CIRCLE_Y = Array.from({ length: 90 }, (_, i) => Math.sin((2 * Math.PI * i) / 89))

/** The Minkowski distance of order p between two points; p ≥ 90 stands for p = ∞ (Chebyshev). */
const minkowskiDist = (a: [number, number], b: [number, number], p: number): number =>
  item(p >= 90 ? cdist([a], [b], 'chebyshev') : cdist([a], [b], 'minkowski', { p }))

/** 1 − cos θ between two vectors (1 when either is the zero vector). */
const cosineDist = (a: [number, number], b: [number, number]): number => item(cdist([a], [b], 'cosine'))

/** The boundary of the L_p ball of radius `radius` around a centre, drawn as a polar curve. */
function ballBoundary(p: number, centre: [number, number], radius: number) {
  const steps = 180
  const x: number[] = []
  const y: number[] = []
  for (let i = 0; i <= steps; i++) {
    const angle = (2 * Math.PI * i) / steps
    const cosA = Math.cos(angle)
    const sinA = Math.sin(angle)
    const r =
      p >= 90 ? 1 / Math.max(Math.abs(cosA), Math.abs(sinA)) : (Math.abs(cosA) ** p + Math.abs(sinA) ** p) ** (-1 / p)
    x.push(centre[0] + radius * r * cosA)
    y.push(centre[1] + radius * r * sinA)
  }
  return { x, y }
}

// Triangle inequality check on cosine distance: u = (1, 0) [0°], v = (1, 1) [45°], w = (0, 1) [90°].
// d(u, w) = 1.0 > d(u, v) + d(v, w) = 0.5858, so the triangle inequality fails.
const TRIANGLE = (() => {
  const dUV = cosineDist([1, 0], [1, 1])
  const dVW = cosineDist([1, 1], [0, 1])
  const dUW = cosineDist([1, 0], [0, 1])
  return { dUV, dVW, dUW, sumIntermediate: dUV + dVW, violates: dUW > dUV + dVW }
})()

export function PairwiseDistanceExplorer() {
  const tk = useTokens()
  const [pVal, setPVal] = useState(2.0)
  const [query, setQuery] = useState<[number, number]>([0.2, 0.3])
  const [contourDist, setContourDist] = useState(1.2)
  const pName = pVal >= 90 ? '\\infty' : String(pVal)

  const unitBall = useMemo(() => ballBoundary(pVal, [0, 0], 1), [pVal])
  const queryContour = useMemo(() => ballBoundary(pVal, query, contourDist), [pVal, query, contourDist])

  // Distances to candidates
  const distances = useMemo(
    () =>
      CANDIDATES.map((c, i) => {
        const cosD = cosineDist(query, c)
        return {
          name: CANDIDATE_NAMES[i],
          l1: minkowskiDist(query, c, 1),
          l2: minkowskiDist(query, c, 2),
          lInf: minkowskiDist(query, c, 100),
          lp: minkowskiDist(query, c, pVal),
          cosD,
          cosSim: 1 - cosD,
        }
      }),
    [query, pVal],
  )

  // Nearest neighbour under the selected metric and under cosine (first of ties, as before).
  const argminOf = (xs: number[]) => xs.reduce((best, v, i) => (v < xs[best] ? i : best), 0)
  const nearestIdx = argminOf(distances.map((d) => d.lp))
  const nearestCosIdx = argminOf(distances.map((d) => d.cosD))

  const buildSearch = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: '$x$ axis', x: [-2.2, 2.5], y: [0, 0], colour: tk.muted, dash: 'dashed', width: 1, opacity: 0.7 },
            { name: '$y$ axis', x: [0, 0], y: [-2.2, 2.5], colour: tk.muted, dash: 'dashed', width: 1, opacity: 0.7 },
            {
              name: 'query direction ray',
              x: [0, query[0] * 2],
              y: [0, query[1] * 2],
              colour: tk.muted,
              width: 1,
              opacity: 0.7,
            },
            { name: `$L_{${pName}}$ level contour`, x: queryContour.x, y: queryContour.y, colour: tk.fg, width: 2 },
          ]),
          points([
            { name: 'candidate points', x: CAND_X, y: CAND_Y, colour: tk.tab0, size: 8 },
            {
              x: [query[0]],
              y: [query[1]],
              labels: [`query $q$: (${fmt(query[0], 2)}, ${fmt(query[1], 2)})`],
              symbol: 'none',
              labelOffset: [6, -12],
              labelColour: tk.fg,
            },
          ]),
        ],
        {
          figure: fig,
          title: `nearest neighbour search under $L_{${pName}}$`,
          aspect: 'equal',
          x: { label: '$x_1$', limits: [-2.2, 2.5] },
          y: { label: '$x_2$', limits: [-2.2, 2.5] },
        },
      ),
    [query, queryContour, pName, tk],
  )

  const buildBall = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: '$u_1$ axis', x: [-1.4, 1.4], y: [0, 0], colour: tk.muted, dash: 'dashed', width: 1, opacity: 0.7 },
            { name: '$u_2$ axis', x: [0, 0], y: [-1.4, 1.4], colour: tk.muted, dash: 'dashed', width: 1, opacity: 0.7 },
            {
              name: '$L_2$ unit circle (reference)',
              x: CIRCLE_X,
              y: CIRCLE_Y,
              colour: tk.muted,
              dash: 'dashed',
              width: 1,
              opacity: 0.7,
            },
            { name: `unit ball ($p = ${pName}$)`, x: unitBall.x, y: unitBall.y, colour: tk.fg, width: 2 },
          ]),
        ],
        {
          figure: fig,
          title: `Minkowski unit ball $\\|u\\|_{${pName}} \\leq 1$`,
          aspect: 'equal',
          x: { label: '$u_1$', limits: [-1.4, 1.4] },
          y: { label: '$u_2$', limits: [-1.4, 1.4] },
        },
      ),
    [unitBall, pName, tk],
  )

  const groups: { title: string; items: { label: string; value: string }[] }[] = [
    {
      title: 'nearest neighbour rankings',
      items: [
        {
          label: `nearest under $L_{${pName}}$`,
          value: `${distances[nearestIdx].name} (${fmt(distances[nearestIdx].lp)})`,
        },
        {
          label: 'nearest under cosine similarity',
          value: `${distances[nearestCosIdx].name} (cosθ = ${fmt(distances[nearestCosIdx].cosSim)})`,
        },
      ],
    },
    {
      title: 'distances from query to candidate B',
      items: [
        { label: 'Manhattan distance $L_1$', value: fmt(distances[1].l1) },
        { label: 'Euclidean distance $L_2$', value: fmt(distances[1].l2) },
        { label: 'Chebyshev distance $L_\\infty$', value: fmt(distances[1].lInf) },
        { label: 'cosine distance ($1 - \\cos\\theta$)', value: fmt(distances[1].cosD) },
      ],
    },
    {
      title: 'metric axiom: triangle inequality',
      items: [
        {
          label: 'cosine distance $d(0^\\circ, 90^\\circ)$',
          value: `${fmt(TRIANGLE.dUW)} > ${fmt(TRIANGLE.sumIntermediate)} (violates!)`,
        },
        { label: 'verdict', value: 'cosine distance is a semi-metric, not a true metric' },
      ],
    },
  ]

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Geometry of Minkowski distances and cosine similarity"
      purpose="Visualizes how the norm parameter p deforms the unit ball from the diamond L1 to the circle L2 and box L∞, demonstrating how metric choice flips nearest-neighbor rankings and why cosine distance violates the triangle inequality."
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="Distance metric" columns={2}>
            <Select
              label="Minkowski norm $p$"
              value={optionOf(pVal)}
              onChange={(v) => setPVal(Number(v))}
              options={P_OPTIONS}
            />
            <NumberField
              label="Contour radius"
              value={contourDist}
              onChange={setContourDist}
              min={0.2}
              max={2.5}
              step={0.05}
            />
          </ControlPanel>
          <ControlPanel title="Query manipulation" columns={2}>
            <NumberField
              label="Query $x_1$"
              value={query[0]}
              onChange={(x) => setQuery([x, query[1]])}
              min={-1.5}
              max={1.5}
              step={0.05}
            />
            <NumberField
              label="Query $x_2$"
              value={query[1]}
              onChange={(y) => setQuery([query[0], y])}
              min={-1.5}
              max={1.5}
              step={0.05}
            />
          </ControlPanel>
        </div>
      }
      caption="Geometry of distance functions in $\mathbb{R}^2$. Left: Candidate points A, B, C, D alongside draggable query point $q$. The ink contour is the $L_p$ level set centered at $q$; as it expands, whichever candidate it touches first is the nearest neighbour. Drag $q$ or change $p$ to observe nearest-neighbour inversions: $L_1$ favours axis-aligned movements (penalising diagonals), $L_2$ treats all rotations symmetrically, and $L_\infty$ measures only the single worst coordinate. Right: The Minkowski unit ball $\{u : \|u\|_p \leq 1\}$, showing how increasing $p$ swells the geometry from the sharp $L_1$ diamond (encouraging sparse coordinate selection) to the isotropic $L_2$ circle and the $L_\infty$ square."
    >
      <div className="flex flex-col gap-4">
        <div className="grid gap-4 md:grid-cols-2">
          <ResponsiveChart
            className="min-w-0"
            square
            build={buildSearch}
            overlay={
              <DraggablePoints
                points={[query]}
                onChange={(pts) => {
                  const p = pts[0]
                  if (p) setQuery([p[0], p[1]])
                }}
                colour={tk.tab1}
                labels={['query q']}
              />
            }
          />
          <ResponsiveChart className="min-w-0" square build={buildBall} />
        </div>
        <div className="grid gap-3 md:grid-cols-3">
          {groups.map((g) => (
            <div key={g.title} className="flex flex-col gap-1.5">
              <span className="text-xs font-medium text-muted-foreground">{g.title}</span>
              <Readouts items={g.items} />
            </div>
          ))}
        </div>
      </div>
    </FigureFrame>
  )
}
