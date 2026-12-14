import { useCallback, useMemo, useState } from 'react'
import { cartesian, points, segments } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  useHeldRange,
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { fitRange } from 'omai-render/figure'
import { barycentreWeights, locallyLinearEmbedding } from 'omai-engine/manifold'
import { pearson } from 'omai-engine/stats'
import { arcSample, type Sampling } from '../_shared/curves'
import { componentCount, neighbourGraph } from '../_shared/graphs'
import { ringSpots } from '../_shared/label-ring'

type Vec2 = [number, number]

const N = 40
const BOX: Vec2 = [-2.8, 2.8]
const SAMPLING_OPTIONS: { value: Sampling; label: string }[] = [
  { value: 'even', label: 'evenly spaced' },
  { value: 'random', label: 'uniform at random' },
  { value: 'denser', label: 'denser at one end' },
]

/** Radius of the ring inside the arc on which the weights are printed. */
const LABEL_RING = 1.55

export function ReconstructionWeights() {
  const tk = useTokens()
  const { values: state, set } = useParams({ sampling: 'random' as Sampling, k: 5, reg: 0.001 })
  const [query, setQuery] = useState<Vec2>([-0.3, 2.3])
  const data = useMemo(() => arcSample(N, state.sampling, 3), [state.sampling])

  // Step 1 at the dragged point: its k nearest sample points and the regularised barycentric weights on them.
  const local = useMemo(() => {
    const order = data.x
      .map((p, j) => [Math.hypot(p[0] - query[0], p[1] - query[1]), j] as const)
      .sort((a, b) => a[0] - b[0])
      .slice(0, state.k)
      .map(([, j]) => j)
    const rows = [query, ...order.map((j) => data.x[j])]
    const neighbours = [order.map((_, a) => a + 1), ...order.map(() => [0])]
    const w = barycentreWeights(rows, neighbours, state.reg)[0]
    const rebuilt: Vec2 = [0, 1].map((c) => w.reduce((s, v, a) => s + v * data.x[order[a]][c], 0)) as Vec2
    return { order, w, rebuilt, error: Math.hypot(rebuilt[0] - query[0], rebuilt[1] - query[1]) }
  }, [data, query, state.k, state.reg])

  // Step 2 on the whole sample: the one-dimensional LLE coordinate against arc length.
  const global = useMemo(() => {
    const z = locallyLinearEmbedding({ nNeighbors: state.k, nComponents: 1, reg: state.reg })
      .fit({ x: data.x })
      .params.embedding.map((r) => r[0])
    const sign = pearson(z, data.arc).statistic >= 0 ? 1 : -1
    return { z: z.map((v) => sign * v), components: componentCount(N, neighbourGraph(data.x, state.k)) }
  }, [data, state.k, state.reg])
  const corr = pearson(global.z, data.arc).statistic

  const zRange = useHeldRange(fitRange(global.z), `${state.sampling}:${state.k}:${state.reg}`)

  const buildPlane = useCallback(
    (fig: Figure) => {
      const nb = local.order.map((j) => data.x[j])
      // The neighbours sit close together on the arc, so their weights are printed apart on a ring inside it, each
      // joined to its point by a faint leader.
      const spots = ringSpots([0, 0], nb, LABEL_RING, 0.75, 0.3)
      return cartesian(
        [
          segments(
            nb.map((p) => ({ from: query, to: [p[0], p[1]] as Vec2 })),
            { name: 'neighbours of the point', colour: tk.muted, width: 1 },
          ),
          segments(
            nb.map((p, a) => ({ from: [p[0], p[1]] as Vec2, to: spots[a] })),
            { colour: tk.muted, width: 0.5, opacity: 0.6 },
          ),
          points([
            { name: 'sample', x: data.x.map((p) => p[0]), y: data.x.map((p) => p[1]), colour: tk.tab0, size: 6 },
            {
              name: 'weights',
              x: spots.map((p) => p[0]),
              y: spots.map((p) => p[1]),
              labels: local.w.map((v) => formatNumber(v)),
              symbol: 'none',
              labelPosition: 'inside',
            },
            { name: 'point', x: [query[0]], y: [query[1]], colour: tk.fg, size: 10 },
            {
              name: 'reconstruction $\\sum_j w_j x_j$',
              x: [local.rebuilt[0]],
              y: [local.rebuilt[1]],
              colour: tk.tab1,
              symbol: 'diamond',
              size: 10,
            },
          ]),
        ],
        { figure: fig, aspect: 'equal', x: { label: '$x_1$', limits: BOX }, y: { label: '$x_2$', limits: BOX } },
      )
    },
    [data, local, query, tk],
  )
  const buildEmbedding = useCallback(
    (fig: Figure) =>
      cartesian([points([{ name: 'LLE coordinate', x: data.arc, y: global.z, colour: tk.tab0, size: 6 }])], {
        figure: fig,
        x: { label: 'arc length', limits: [0, 8.5] },
        y: { label: 'LLE coordinate', limits: zRange },
      }),
    [data, global, zRange, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Reconstruction weights at one point, and the embedding they build"
      controls={
        <>
          <Choice
            label="sampling"
            value={state.sampling}
            options={SAMPLING_OPTIONS}
            onChange={(sampling) => set({ sampling })}
          />
          <NumberField
            label="$k$ (neighbours)"
            value={state.k}
            onChange={(k) => set({ k })}
            min={2}
            max={12}
            step={1}
            integer
            ladder={[3, 5, 8, 10]}
          />
          <NumberField
            label="regularisation $\varepsilon$"
            value={state.reg}
            onChange={(reg) => set({ reg })}
            min={0.000001}
            max={10}
            step={0.001}
            ladder={[0.001, 0.1, 1, 10]}
          />
        </>
      }
      caption="Left: 40 points on an arc of radius 2. Drag the green point: its $k$ nearest sample points (blue) carry the weights printed inside the arc and joined to them by faint lines (engine barycentreWeights, regularised by $\varepsilon$ times the trace of the local Gram matrix), and the orange diamond is their weighted sum. With more neighbours than the 2 dimensions need, many weight vectors rebuild the point exactly, and $\varepsilon$ picks the smallest; a large $\varepsilon$ flattens the weights toward $1/k$ and the reconstruction drifts. Right: the one-dimensional LLE coordinate of every sample point against its arc length. Sampled at random, the points fall into clumps: with $k = 5$ the neighbour graph splits into 3 pieces and the coordinate jumps between them (correlation below 0.8); $k = 8$ joins them (0.9996). Evenly spaced points embed correctly from $k = 3$."
      readouts={[
        { label: 'reconstruction error', value: formatNumber(local.error) },
        { label: '$\\sum_j w_j$', value: formatNumber(local.w.reduce((s, v) => s + v, 0)) },
        { label: 'graph components', value: String(global.components) },
        { label: 'correlation with arc length', value: formatNumber(corr) },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          square
          build={buildPlane}
          overlay={
            <DraggablePoints
              points={[query]}
              constrain={inBox(BOX, BOX)}
              onChange={(pts) => {
                const p = pts[0]
                if (p) setQuery([p[0], p[1]])
              }}
              colour={tk.tab2}
              labels={['point being reconstructed']}
            />
          }
        />
        <ResponsiveChart className="min-w-0" aspect={720 / 340} narrowAspect={350 / 340} build={buildEmbedding} />
      </div>
    </FigureFrame>
  )
}
