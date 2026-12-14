import { useCallback, useMemo } from 'react'
import { cartesian, points, segments } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, useHeldRange } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { fitRange } from 'omai-render/figure'
import { classicalMds } from 'omai-engine/manifold'
import { pearson } from 'omai-engine/stats'
import { componentCount, graphDistances, neighbourGraph } from '../_shared/graphs'
import { swissRollSample } from '../_shared/rolls'

const N = 200
/** An edge whose ends lie more than half a turn apart along the roll jumps between layers: a short circuit. */
const HALF_TURN = Math.PI

export function IsomapSpiral() {
  const data = useMemo(() => swissRollSample(N, { noise: 0.2, seed: 1, dimension: 2 }), [])
  const { values: state, set } = useParams({ k: 8 })
  const tk = useTokens()
  const fit = useMemo(() => {
    const edges = neighbourGraph(data.x, state.k)
    const g = graphDistances(N, edges)
    const finite = g.flat().filter(Number.isFinite)
    // A disconnected graph has infinite geodesics; cap them so the embedding still renders, and say so in the readout.
    const cap = 1.5 * Math.max(...finite)
    const { embedding } = classicalMds(
      g.map((row) => row.map((v) => (Number.isFinite(v) ? v : cap))),
      1,
    )
    const z = embedding.map((r) => r[0])
    // Fix the sign so that the embedding increases along the roll.
    const sign = pearson(z, data.arc).statistic >= 0 ? 1 : -1
    const isShort = (i: number, j: number) => Math.abs(data.t[i] - data.t[j]) > HALF_TURN
    const segment = (i: number, j: number) => ({
      from: [data.x[i][0], data.x[i][1]] as [number, number],
      to: [data.x[j][0], data.x[j][1]] as [number, number],
    })
    return {
      z: z.map((v) => sign * v),
      components: componentCount(N, edges),
      graph: edges.filter(([i, j]) => !isShort(i, j)).map(([i, j]) => segment(i, j)),
      shorts: edges.filter(([i, j]) => isShort(i, j)).map(([i, j]) => segment(i, j)),
      shortCount: edges.filter(([i, j]) => isShort(i, j)).length,
      edges: edges.length,
    }
  }, [data, state.k])
  const corr = pearson(fit.z, data.arc).statistic

  const yRange = useHeldRange(fitRange(fit.z))

  const buildSpiral = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          segments(fit.graph, { name: 'neighbour edges', colour: tk.muted, width: 1 }),
          ...(fit.shortCount > 0 ? [segments(fit.shorts, { name: 'short circuits', colour: tk.tab1, width: 2 })] : []),
          points([
            {
              name: 'points',
              x: data.x.map((p) => p[0]),
              y: data.x.map((p) => p[1]),
              colour: tk.tab0,
              size: 5,
            },
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: '$x_1$', limits: [-15, 15] },
          y: { label: '$x_3$', limits: [-15, 15] },
        },
      ),
    [data, fit, tk],
  )
  const buildEmbedding = useCallback(
    (fig: Figure) =>
      cartesian([points([{ name: 'embedding', x: data.arc, y: fit.z, colour: tk.tab0, size: 5 }])], {
        figure: fig,
        x: { label: 'arc length along the roll', limits: [0, 90] },
        y: { label: 'Isomap coordinate', limits: yRange },
      }),
    [data, fit, yRange, tk],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Isomap unrolls the Swiss roll, until one edge short-circuits it"
      controls={
        <NumberField
          label="$k$ (neighbours)"
          value={state.k}
          onChange={(k) => set({ k })}
          min={3}
          max={20}
          step={1}
          integer
          ladder={[5, 6, 8, 12, 13, 16]}
        />
      }
      caption="Left: 200 points of the Swiss roll seen end on (the engine's swissRoll, noise 0.2) (blue) and their $k$-nearest-neighbour graph (grey). Right: the one-dimensional Isomap coordinate of each point against its arc length along the roll. With $k$ from 6 to 12 the graph follows the spiral and the points fall on a straight line (correlation 1.000). At $k = 13$ three edges jump between layers (orange) and the correlation drops to 0.07: the shortest paths cut across the roll. With $k$ of 5 or less the graph falls into pieces."
      readouts={[
        { label: 'components', value: String(fit.components) },
        { label: 'edges', value: String(fit.edges) },
        { label: 'short circuits', value: String(fit.shortCount) },
        { label: 'correlation with arc length', value: formatNumber(corr) },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" square build={buildSpiral} />
        <ResponsiveChart className="min-w-0" aspect={720 / 340} narrowAspect={350 / 340} build={buildEmbedding} />
      </div>
    </FigureFrame>
  )
}
