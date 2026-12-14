import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines, plotRectOf, points, segments, type Layer, type PlotOptions } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { ringSpots } from '../_shared/label-ring'
import { type Point, twoDensities, umapView } from '../_shared/neighbourhoods'

const X_RANGE: [number, number] = [-4, 6]
const Y_RANGE: [number, number] = [-4, 4]
const CIRCLE = Array.from({ length: 73 }, (_, i) => (2 * Math.PI * i) / 72)

export function FuzzyMembership() {
  const tk = useTokens()
  const data = useMemo(() => twoDensities(5), [])
  const [query, setQuery] = useState<Point>([-1.2, 0.6])
  const { values: state, set } = useParams({ k: 8 })
  const view = useMemo(() => umapView(data.points, query, state.k), [data, query, state.k])
  const forwardSum = view.neighbours.reduce((s, v) => s + v.forward, 0)

  const buildPlane = useCallback(
    (fig: Figure) => {
      const ring = (r: number) => ({
        x: CIRCLE.map((a) => query[0] + r * Math.cos(a)),
        y: CIRCLE.map((a) => query[1] + r * Math.sin(a)),
      })
      const nb = view.neighbours
      const spokes = nb.map((v) => ({ from: query, to: data.points[v.j] }))
      const options: PlotOptions = {
        figure: fig,
        aspect: 'equal',
        x: { label: '$x_1$', limits: X_RANGE },
        y: { label: '$x_2$', limits: Y_RANGE },
      }
      const base: Layer[] = [
        lines([
          { name: '$\\rho_i$', ...ring(view.rho), colour: tk.fg, width: 1 },
          { name: '$\\rho_i + \\sigma_i$', ...ring(view.rho + view.sigma), colour: tk.muted, width: 1, dash: 'dashed' },
        ]),
        segments(spokes, { name: 'edges to the $k - 1$ neighbours', colour: tk.tab2, width: 1 }),
        points([
          {
            name: 'dense group',
            x: data.points.slice(0, 30).map((p) => p[0]),
            y: data.points.slice(0, 30).map((p) => p[1]),
            colour: tk.tab0,
            size: 6,
          },
          {
            name: 'sparse group',
            x: data.points.slice(30).map((p) => p[0]),
            y: data.points.slice(30).map((p) => p[1]),
            colour: tk.tab1,
            size: 6,
          },
        ]),
      ]
      // The neighbours of a point in the dense group lie within a few pixels of one another, so their memberships
      // are printed apart on a ring about point i, just outside the farthest neighbour, each joined to its point by a
      // faint leader. Label boxes in data units from the plot's scale (11 px text, 6.2 px a character).
      const { rect, ranges } = plotRectOf(base, options)
      const perUnit = rect.width / ((ranges.x?.[1] ?? 1) - (ranges.x?.[0] ?? 0))
      const texts = nb.map((v) => formatNumber(v.forward))
      const width = (6.2 * Math.max(1, ...texts.map((t) => t.length)) + 6) / perUnit
      const height = 15 / perUnit
      const far = Math.max(0, ...nb.map((v) => v.distance))
      const radius = Math.max(far + height * 1.5, (nb.length * (width + height)) / 2 / (2 * Math.PI))
      const spots = ringSpots(
        query,
        nb.map((v) => data.points[v.j]),
        radius,
        width,
        height,
      )
      return cartesian(
        [
          ...base,
          segments(
            nb.map((v, a) => ({ from: data.points[v.j], to: spots[a] })),
            { colour: tk.muted, width: 0.5, opacity: 0.6 },
          ),
          points([
            {
              name: '$w(j \\mid i)$',
              x: spots.map((p) => p[0]),
              y: spots.map((p) => p[1]),
              labels: texts,
              symbol: 'none',
              labelPosition: 'inside',
              labelColour: tk.fg,
            },
            { name: 'point $i$', x: [query[0]], y: [query[1]], colour: tk.fg, symbol: 'diamond', size: 12 },
          ]),
        ],
        options,
      )
    },
    [data, view, query, tk],
  )
  const curve = useMemo(() => {
    const top = Math.max(...view.neighbours.map((v) => v.distance), view.rho + 3 * view.sigma) * 1.1
    const d = Array.from({ length: 121 }, (_, i) => (top * i) / 120)
    return { d, w: d.map((v) => Math.exp(-Math.max(0, v - view.rho) / view.sigma)), top }
  }, [view])
  const buildCurve = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: '$\\exp(-(d - \\rho_i)/\\sigma_i)$', x: curve.d, y: curve.w, colour: tk.muted }]),
          points([
            {
              name: '$w(j \\mid i)$, from $i$',
              x: view.neighbours.map((v) => v.distance),
              y: view.neighbours.map((v) => v.forward),
              colour: tk.tab2,
              size: 7,
            },
            {
              name: '$w(i \\mid j)$, from $j$',
              x: view.neighbours.map((v) => v.distance),
              y: view.neighbours.map((v) => v.backward),
              colour: tk.tab0,
              size: 6,
              symbol: 'triangle',
            },
            {
              name: 'fuzzy union $w_{ij}$',
              x: view.neighbours.map((v) => v.distance),
              y: view.neighbours.map((v) => v.union),
              colour: tk.fg,
              symbol: 'diamond',
              size: 8,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'distance from point $i$', limits: [0, curve.top] },
          y: { label: 'membership', limits: [0, 1.05] },
        },
      ),
    [curve, view, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="One point's fuzzy memberships"
      controls={
        <NumberField
          label="$k$ (n_neighbors, the point included)"
          value={state.k}
          onChange={(k) => set({ k })}
          min={3}
          max={30}
          step={1}
          integer
          ladder={[4, 8, 15, 30]}
        />
      }
      caption="Drag the ink diamond, point $i$. Left: the edges (green) from $i$ to its $k - 1$ nearest other points, labelled with the memberships $w(j \mid i)$ that $i$ gives them; the solid ink circle has radius $\rho_i$, the distance to the nearest neighbour, and the dashed grey one $\rho_i + \sigma_i$. Right: the memberships against distance (green dots), on the curve $\exp(-(d - \rho_i)/\sigma_i)$ (grey). Every point gives its nearest neighbour membership 1 and its memberships sum to $\log_2 k$, so $\sigma_i$ is small in the dense group (blue) and large in the sparse one (orange). Blue triangles are the memberships the neighbours give back (0 when $i$ is not among their own neighbours); ink diamonds are the fuzzy unions $a + b - ab$ that become the graph's edge weights. Memberships from the engine's fuzzySimplicialSet."
      readouts={[
        { label: '$\\rho_i$', value: formatNumber(view.rho) },
        { label: '$\\sigma_i$', value: formatNumber(view.sigma) },
        { label: '$\\sum_j w(j \\mid i)$', value: formatNumber(forwardSum) },
        { label: '$\\log_2 k$', value: formatNumber(Math.log2(state.k)) },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          aspect={1.25}
          build={buildPlane}
          overlay={
            <DraggablePoints
              points={[query]}
              constrain={inBox(X_RANGE, Y_RANGE)}
              onChange={(pts) => {
                const p = pts[0]
                if (p) setQuery([p[0], p[1]])
              }}
              // Transparent and wider than the diamond, so point i shows through its handle.
              colour="transparent"
              radius={10}
              labels={['point i']}
            />
          }
        />
        <ResponsiveChart className="min-w-0" aspect={1.25} build={buildCurve} />
      </div>
    </FigureFrame>
  )
}
