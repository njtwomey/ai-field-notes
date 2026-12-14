import { useCallback } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { bareChart, colouredNodes, divergingColour, edgeCurve } from '../../_shared/graph-drawing'
import { EDGES, EIGENVALUES, EIGENVECTORS, N, POSITIONS, signChanges } from '../_shared/sensorGraph'

const INDEX = EIGENVALUES.map((_, k) => k)
const GRAPH_RANGE = { x: [-0.6, 5.6] as [number, number], y: [-0.6, 4.6] as [number, number] }
const EDGE_CURVE = edgeCurve(POSITIONS, EDGES)
/** The plot height of the two panels, in pixels, at a half-page width. */
const ASPECT = 352 / 280

/** The eigenvectors of the Laplacian of a 30-node graph, drawn on the graph: graph frequencies ordered by smoothness. */
export function GraphFrequencies() {
  const { values, set } = useParams({ k: 1 })
  const { k } = values
  const t = useTokens()
  const u = EIGENVECTORS[k]

  const buildGraph = useCallback(
    (fig: Figure) => {
      const bound = Math.max(...u.map(Math.abs)) || 1
      const colours = u.map((v) => divergingColour(t.mode, (v / bound + 1) / 2))
      return bareChart(
        fig,
        [
          lines([{ name: 'edges', ...EDGE_CURVE, colour: t.muted, width: 1.5 }]),
          points(colouredNodes(POSITIONS, colours, { name: 'node', size: 13 })),
        ],
        GRAPH_RANGE,
        { title: `eigenvector $u_{${k}}$ on the graph` },
      )
    },
    [u, k, t],
  )
  const buildSpectrum = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([
            { name: 'eigenvalue', x: INDEX, y: EIGENVALUES, colour: t.muted, size: 6 },
            { name: 'chosen', x: [k], y: [EIGENVALUES[k]], colour: t.fg, size: 10 },
          ]),
        ],
        {
          figure: fig,
          title: 'spectrum',
          x: { label: 'index k', limits: [-1, N], ticks: { interval: 5 } },
          y: { label: 'eigenvalue $\\lambda_k$', limits: [0, 8] },
        },
      ),
    [k, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Graph frequencies"
      controls={
        <NumberField
          label="eigenvector index $k$"
          value={k}
          onChange={(v) => set({ k: v })}
          min={0}
          max={N - 1}
          step={1}
          integer
        />
      }
      caption={`A graph of ${N} points, each joined to its 3 nearest neighbours (${EDGES.length} edges). Left: the eigenvector $u_k$ of the Laplacian $L = D - A$, one value per node, coloured on a scale diverging about zero. Right: the eigenvalues $\\lambda_0 \\le \\lambda_1 \\le \\dots$ in ascending order. Drag the vertical line on the right, or type $k$, to choose the eigenvector. $u_0$ is constant with $\\lambda_0 = 0$. $u_1$ and $u_2$ each split the graph into one positive and one negative region, like the slowest vibrations of a drum. Eigenvectors with large $k$ alternate between neighbours. $\\lambda_k$ is the eigenvector's Dirichlet energy, the sum over edges of its squared differences, and the count of edges with a sign change rises from 0 at $k = 0$ to about 40 at the top of the spectrum, not quite monotonically.`}
      readouts={[
        {
          label: 'eigenvalue $\\lambda_k = u_k^\\top L u_k$',
          value: formatNumber(Number(EIGENVALUES[k].toPrecision(3))),
        },
        { label: 'edges with a sign change', value: `${signChanges(u)} of ${EDGES.length}` },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={ASPECT} build={buildGraph} />
        <ResponsiveChart
          className="min-w-0"
          aspect={ASPECT}
          build={buildSpectrum}
          overlay={
            <DraggableLine
              colour={t.tab0}
              axis="x"
              value={k}
              onChange={(x) => set({ k: Math.max(0, Math.min(N - 1, Math.round(x))) })}
              min={0}
              max={N - 1}
              step={1}
              label="$k$"
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
