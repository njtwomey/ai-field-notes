import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Choice } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { barycentric } from 'omai-engine/numerics/interpolate'
import { toFlat } from 'omai-engine/tensor'
import {
  barycentricWeights,
  chebyshevNodes,
  equispacedNodes,
  lebesgueFunction,
  nodePolynomial,
} from '../_shared/splines'

type Nodes = 'equispaced' | 'chebyshev'
type Lower = 'omega' | 'lebesgue'

const runge = (x: number) => 1 / (1 + 25 * x * x)
const GRID = Array.from({ length: 801 }, (_, i) => -1 + i / 400)
const RUNGE = GRID.map(runge)
const NODE_OPTIONS = [
  { value: 'equispaced' as const, label: 'equispaced' },
  { value: 'chebyshev' as const, label: 'Chebyshev' },
]
const LOWER_OPTIONS = [
  { value: 'omega' as const, label: 'node polynomial' },
  { value: 'lebesgue' as const, label: 'Lebesgue function' },
]

/**
 * Runge's function 1 / (1 + 25 x^2) and its interpolating polynomial of degree n at equispaced or Chebyshev nodes,
 * with the node polynomial or the Lebesgue function below.
 */
export function RungeExplorer() {
  const { values, set } = useParams<{ n: number; nodes: Nodes; lower: Lower }>({
    n: 10,
    nodes: 'equispaced',
    lower: 'omega',
  })
  const tokens = useTokens()

  const r = useMemo(() => {
    const x = values.nodes === 'equispaced' ? equispacedNodes(values.n + 1, -1, 1) : chebyshevNodes(values.n + 1, -1, 1)
    const y = x.map(runge)
    const w = barycentricWeights(x)
    const p = toFlat(barycentric(x, y, w).evaluate(GRID))
    const err = Math.max(...GRID.map((u, i) => Math.abs((p[i] ?? 0) - runge(u))))
    const omega = GRID.map((u) => Math.max(Math.abs(nodePolynomial(x, u)), 1e-12))
    const leb = GRID.map((u) => lebesgueFunction(x, w, u))
    return { x, y, p, err, omega, leb, maxOmega: Math.max(...omega), lambda: Math.max(...leb) }
  }, [values.n, values.nodes])

  const buildTop = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'f(x) = 1 / (1 + 25x²)', x: GRID, y: RUNGE, colour: tokens.tab1, dash: 'dashed' },
            { name: `interpolant of degree ${values.n}`, x: GRID, y: r.p, colour: tokens.tab0 },
          ]),
          points([{ name: 'nodes', x: r.x, y: r.y, colour: tokens.tab0 }]),
        ],
        { figure: fig, x: { label: 'x', limits: [-1, 1] }, y: { label: 'y', limits: [-1, 2] } },
      ),
    [r, values.n, tokens],
  )

  const omegaPanel = values.lower === 'omega'
  const buildLower = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            omegaPanel
              ? { name: '|ω(x)| = |∏(x − xⱼ)|', x: GRID, y: r.omega, colour: tokens.tab0 }
              : { name: 'Lebesgue function Σ|ℓⱼ(x)|', x: GRID, y: r.leb, colour: tokens.tab0 },
          ]),
        ],
        {
          figure: fig,
          legend: true,
          x: { label: 'x', limits: [-1, 1] },
          y: { scale: 'log', limits: omegaPanel ? [1e-9, 1] : [1, 2e4] },
        },
      ),
    [r, omegaPanel, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Runge's phenomenon"
      caption="Raise the degree $n$ with equispaced nodes: the interpolant converges in the middle and oscillates ever more wildly near $\pm 1$. Switch to Chebyshev nodes: the error falls at every $x$. The lower panel shows why. The node polynomial $\omega$ sets the size of the error term, and the Lebesgue function bounds how much the interpolant can amplify errors in the data."
      controls={
        <>
          <NumberField
            label="Degree n (n + 1 nodes)"
            value={values.n}
            onChange={(v) => set({ n: v })}
            min={2}
            max={24}
            step={1}
            integer
            format={(v) => String(v)}
          />
          <Choice label="Nodes" value={values.nodes} options={NODE_OPTIONS} onChange={(v) => set({ nodes: v })} />
          <Choice
            label="Lower panel"
            value={values.lower}
            options={LOWER_OPTIONS}
            onChange={(v) => set({ lower: v })}
          />
        </>
      }
      readouts={[
        { label: 'max |f − p|', value: formatNumber(r.err) },
        { label: 'max |ω|', value: r.maxOmega.toExponential(2) },
        { label: '2⁻ⁿ (Chebyshev optimum)', value: (2 ** -values.n).toExponential(2) },
        { label: 'Lebesgue constant Λ', value: formatNumber(r.lambda) },
      ]}
    >
      <div className="flex flex-col gap-2">
        <ResponsiveChart aspect={2.4} narrowAspect={1.4} build={buildTop} />
        <ResponsiveChart aspect={3.3} narrowAspect={2} build={buildLower} />
      </div>
    </FigureFrame>
  )
}
