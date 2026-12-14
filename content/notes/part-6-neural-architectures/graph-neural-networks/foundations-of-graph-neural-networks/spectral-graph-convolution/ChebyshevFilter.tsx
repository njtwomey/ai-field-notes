import { useCallback, useMemo } from 'react'
import { cartesian, type Layer, lines, points, rug } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  DraggablePoints,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { chebyshevFilter, floydWarshall, spectralFilter } from 'omai-engine/graph'
import { chebyshev } from 'omai-engine/numerics/approximation'
import { tensor, toArray, toFlat } from 'omai-engine/tensor'
import { bareChart, colouredNodes, divergingColour, edgeCurve, type Point } from '../../_shared/graph-drawing'
import { chebyshevInterpolation } from '../_shared/chebyshev-interpolation'
import { EDGES, EIGENVALUES, GRAPH, LAPLACIAN, N, POSITIONS } from '../_shared/sensorGraph'

const LAMBDA_MAX = EIGENVALUES[N - 1]
const DOMAIN: [number, number] = [0, LAMBDA_MAX]
const GRID = Array.from({ length: 241 }, (_, i) => (i / 240) * LAMBDA_MAX)
const HOPS = toArray(floydWarshall(GRAPH, { weighted: false }).distance) as number[][]
const GRAPH_RANGE = { x: [-0.6, 5.6] as [number, number], y: [-0.6, 4.6] as [number, number] }
const EDGE_CURVE = edgeCurve(POSITIONS, EDGES)

type Target = 'low-pass' | 'heat' | 'band-pass'
const TARGET_OPTIONS: { value: Target; label: string }[] = [
  { value: 'low-pass', label: 'ideal low-pass $\\mathbb{1}[\\lambda \\leq \\lambda_c]$' },
  { value: 'heat', label: 'heat kernel $\\exp(-\\lambda/\\lambda_c)$' },
  { value: 'band-pass', label: 'band-pass around $\\lambda_c$' },
]
const TARGETS: Record<Target, (cut: number) => (lambda: number) => number> = {
  'low-pass': (cut) => (l) => (l <= cut ? 1 : 0),
  heat: (cut) => (l) => Math.exp(-l / cut),
  'band-pass': (cut) => (l) => Math.exp(-((l - cut) ** 2) / (2 * 0.6 ** 2)),
}
const snapCutoff = (x: number) => Math.max(0.1, Math.min(7.2, Math.round(x * 20) / 20))

const nearestNode = ([x, y]: Point) =>
  POSITIONS.reduce((best, p, i) => {
    const d = (p[0] - x) ** 2 + (p[1] - y) ** 2
    const b = POSITIONS[best]
    return d < (b[0] - x) ** 2 + (b[1] - y) ** 2 ? i : best
  }, 0)

/**
 * A spectral filter and its degree-K Chebyshev approximation (interpolation at the first-kind nodes, engine
 * `chebyshevFilter`): the frequency responses, and the two filters applied to an impulse at one node.
 */
export function ChebyshevFilter() {
  const { values, set } = useParams({ target: 'low-pass' as Target, cutoff: 2, order: 2, source: 14 })
  const { target, cutoff, order, source } = values
  const t = useTokens()
  const g = useMemo(() => TARGETS[target](cutoff), [target, cutoff])
  const theta = useMemo(() => chebyshevInterpolation(g, order, DOMAIN), [g, order])
  const series = useMemo(() => chebyshev(theta, DOMAIN), [theta])
  const approx = useMemo(() => toFlat(series.evaluate(GRID)), [series])
  const exactCurve = useMemo(() => GRID.map(g), [g])

  const impulse = useMemo(() => Array.from({ length: N }, (_, i) => (i === source ? 1 : 0)), [source])
  // Σ_k θ_k T_k(L̃) δ_s with L̃ = 2L/λmax − I, by the three-term recurrence.
  const cheb = useMemo(
    () => toFlat(chebyshevFilter(LAPLACIAN, impulse, theta, { lambdaMax: LAMBDA_MAX })),
    [impulse, theta],
  )
  // The exact spectral filter U g(Λ) Uᵀ δ_s.
  const exact = useMemo(() => toFlat(spectralFilter(LAPLACIAN, impulse, (w) => tensor(toFlat(w).map(g)))), [g, impulse])
  const hops = HOPS[source]
  const within = hops.filter((h) => h <= order).length
  const nonZero = (y: number[]) => y.filter((v) => Math.abs(v) > 1e-12).length
  const onSpectrum = toFlat(series.evaluate(EIGENVALUES))
  const worst = Math.max(...EIGENVALUES.map((l, k) => Math.abs(onSpectrum[k] - g(l))))

  const buildResponse = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'target $g(\\lambda)$', x: GRID, y: exactCurve, colour: t.fg, dash: 'dashed' },
            { name: `Chebyshev, $K$ = ${order}`, x: GRID, y: approx, colour: t.tab0 },
          ]),
          rug(EIGENVALUES, { colour: t.muted }),
        ],
        {
          figure: fig,
          title: 'frequency response',
          x: { label: 'eigenvalue $\\lambda$', limits: [0, LAMBDA_MAX] },
          y: { label: 'gain', limits: [-0.4, 1.4] },
        },
      ),
    [exactCurve, approx, order, t],
  )

  const filterChart = useCallback(
    (y: readonly number[], title: string, splitZeros: boolean) => (fig: Figure) => {
      const bound = Math.max(1e-9, ...exact.map(Math.abs), ...cheb.map(Math.abs))
      const on = POSITIONS.map((_, i) => i).filter((i) => !splitZeros || Math.abs(y[i]) > 1e-12)
      const off = POSITIONS.map((_, i) => i).filter((i) => splitZeros && Math.abs(y[i]) <= 1e-12)
      const layers: Layer[] = [lines([{ name: 'edges', ...EDGE_CURVE, colour: t.muted, width: 1.5 }])]
      const sets = [
        ...(off.length > 0
          ? [
              {
                name: 'exactly zero',
                x: off.map((i) => POSITIONS[i][0]),
                y: off.map((i) => POSITIONS[i][1]),
                colour: t.muted,
                size: 9,
              },
            ]
          : []),
        ...colouredNodes(
          on.map((i) => POSITIONS[i]),
          on.map((i) => divergingColour(t.mode, (y[i] / bound + 1) / 2)),
          { name: 'node', size: 13 },
        ),
        {
          x: [POSITIONS[source][0]],
          y: [POSITIONS[source][1]],
          labels: ['impulse'],
          labelOffset: [0, -14] as const,
          labelColour: t.fg,
          symbol: 'none',
        },
      ]
      layers.push(points(sets))
      return bareChart(fig, layers, GRAPH_RANGE, { title })
    },
    [exact, cheb, source, t],
  )
  const buildCheb = useMemo(() => filterChart(cheb, `Chebyshev filter, K = ${order}`, true), [filterChart, cheb, order])
  const buildExact = useMemo(() => filterChart(exact, 'exact spectral filter', false), [filterChart, exact])

  const sourceHandle = (
    <DraggablePoints
      points={[POSITIONS[source]]}
      colour={t.tab1}
      labels={['impulse']}
      onChange={(pts) => {
        const p = pts[0]
        if (p) set({ source: nearestNode(p) })
      }}
    />
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Chebyshev filters are local"
      controls={
        <>
          <Select
            label="target response $g(\lambda)$"
            value={target}
            options={TARGET_OPTIONS}
            onChange={(v) => set({ target: v })}
          />
          <NumberField
            label="$\lambda_c$"
            value={cutoff}
            onChange={(v) => set({ cutoff: snapCutoff(v) })}
            min={0.1}
            max={7.2}
            step={0.05}
          />
          <NumberField
            label="polynomial degree $K$"
            value={order}
            onChange={(v) => set({ order: v })}
            min={0}
            max={25}
            step={1}
            integer
            ladder={[1, 2, 3, 5, 10, 20]}
          />
          <NumberField
            label="impulse node"
            value={source}
            onChange={(v) => set({ source: v })}
            min={0}
            max={N - 1}
            step={1}
            integer
          />
        </>
      }
      caption={`Top: a target frequency response $g(\\lambda)$ on the spectrum of the ${N}-node graph (dashed), its degree-$K$ Chebyshev approximation (coloured), and the graph's eigenvalues (ticks). Drag the vertical line to move $\\lambda_c$. Bottom: both filters applied to an impulse at one node; drag the marker to another node. The exact filter $U g(\\Lambda) U^\\top$ needs every eigenvector and spreads over the whole graph. The Chebyshev filter needs only $K$ products with the rescaled Laplacian, and its response is exactly zero (small grey dots) at every node more than $K$ hops from the impulse. Raising $K$ fits the target more closely and widens the neighbourhood; a sharp cut-off needs a high degree and rings near the jump.`}
      readouts={[
        { label: 'nodes within $K$ hops', value: `${within} of ${N}` },
        { label: 'non-zero nodes: Chebyshev / exact', value: `${nonZero(cheb)} / ${nonZero(exact)}` },
        {
          label: '$\\max |g_K(\\lambda_k) - g(\\lambda_k)|$ on the spectrum',
          value: formatNumber(Number(worst.toPrecision(3))),
        },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <div className="min-w-0 md:col-span-2">
          <ResponsiveChart
            aspect={720 / 250}
            narrowAspect={352 / 250}
            build={buildResponse}
            overlay={
              <DraggableLine
                colour={t.tab1}
                axis="x"
                value={cutoff}
                onChange={(x) => set({ cutoff: snapCutoff(x) })}
                min={0.1}
                max={7.2}
                step={0.05}
                label="$\lambda_c$"
              />
            }
          />
        </div>
        <ResponsiveChart className="min-w-0" aspect={352 / 250} build={buildCheb} overlay={sourceHandle} />
        <ResponsiveChart className="min-w-0" aspect={352 / 250} build={buildExact} overlay={sourceHandle} />
      </div>
    </FigureFrame>
  )
}
