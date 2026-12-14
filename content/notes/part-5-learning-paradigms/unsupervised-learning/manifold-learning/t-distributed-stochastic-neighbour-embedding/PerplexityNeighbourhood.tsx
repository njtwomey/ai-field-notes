import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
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
import { type Point, tsneView, twoDensities } from '../_shared/neighbourhoods'

const X_RANGE: [number, number] = [-4, 6]
const Y_RANGE: [number, number] = [-4, 4]
const CIRCLE = Array.from({ length: 73 }, (_, i) => (2 * Math.PI * i) / 72)

export function PerplexityNeighbourhood() {
  const tk = useTokens()
  const data = useMemo(() => twoDensities(5), [])
  const [query, setQuery] = useState<Point>([-1.2, 0.6])
  const { values: state, set } = useParams({ perplexity: 10 })
  const view = useMemo(() => tsneView(data.points, query, state.perplexity), [data, query, state.perplexity])

  // How many neighbours hold 90% of the probability, largest first.
  const holding = useMemo(() => {
    const sorted = [...view.p].sort((a, b) => b - a)
    let total = 0
    for (let i = 0; i < sorted.length; i++) {
      total += sorted[i]
      if (total >= 0.9) return i + 1
    }
    return sorted.length
  }, [view])

  const buildPlane = useCallback(
    (fig: Figure) => {
      const ring = (r: number) => ({
        x: CIRCLE.map((a) => query[0] + r * Math.cos(a)),
        y: CIRCLE.map((a) => query[1] + r * Math.sin(a)),
      })
      const sets = [0, 1].map((g) => {
        const idx = data.group.flatMap((v, i) => (v === g ? [i] : []))
        return {
          name: g === 0 ? 'dense group' : 'sparse group',
          x: idx.map((i) => data.points[i][0]),
          y: idx.map((i) => data.points[i][1]),
          sizes: idx.map((i) => 0.002 + view.p[i]),
          sizeRange: [3, 26] as [number, number],
          colour: g === 0 ? tk.tab0 : tk.tab1,
        }
      })
      return cartesian(
        [
          lines([
            { name: '$\\sigma$', ...ring(view.sigma), colour: tk.fg, width: 1 },
            { name: '$2\\sigma$', ...ring(2 * view.sigma), colour: tk.muted, width: 1, dash: 'dashed' },
          ]),
          points(sets),
          points([{ name: 'point $i$', x: [query[0]], y: [query[1]], colour: tk.fg, symbol: 'diamond', size: 12 }]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: '$x_1$', limits: X_RANGE },
          y: { label: '$x_2$', limits: Y_RANGE },
        },
      )
    },
    [data, view, query, tk],
  )
  const curve = useMemo(() => {
    const top = Math.max(...view.distances.filter((_, j) => view.p[j] > 1e-4), 4 * view.sigma)
    const d = Array.from({ length: 121 }, (_, i) => (top * i) / 120)
    const z = view.distances.reduce((s, dj) => s + Math.exp(-(dj * dj) / (2 * view.sigma ** 2)), 0)
    return { d, p: d.map((v) => Math.exp(-(v * v) / (2 * view.sigma ** 2)) / z), top }
  }, [view])
  const buildCurve = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: '$\\exp(-d^2/2\\sigma^2) / Z$', x: curve.d, y: curve.p, colour: tk.muted }]),
          points([{ name: '$p(j \\mid i)$', x: view.distances, y: view.p, colour: tk.tab0, size: 6 }]),
        ],
        {
          figure: fig,
          x: { label: 'distance from point $i$', limits: [0, curve.top] },
          y: { label: '$p(j \\mid i)$', limits: [0, Math.max(0.05, ...view.p) * 1.1] },
        },
      ),
    [curve, view, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Perplexity sets each point's bandwidth"
      controls={
        <NumberField
          label="perplexity"
          value={state.perplexity}
          onChange={(perplexity) => set({ perplexity })}
          min={2}
          max={40}
          step={1}
          integer
          ladder={[2, 5, 10, 20, 30]}
        />
      }
      caption="Drag the diamond, point $i$. Left: 30 points in a dense group (standard deviation 0.3) and 30 in a sparse one (1.2); each marker's area shows $p(j \mid i)$, and the circles have radii $\sigma_i$ and $2\sigma_i$, from the engine's perplexity calibration. Right: $p(j \mid i)$ against distance, with the Gaussian it comes from. The entropy is always $\log_2$ of the perplexity, so about the same number of points share the probability wherever $i$ sits: at perplexity 10, $\sigma_i$ is about 0.11 inside the dense group and 0.5 inside the sparse one."
      readouts={[
        { label: '$\\sigma_i$', value: formatNumber(view.sigma) },
        { label: 'entropy (bits)', value: formatNumber(view.entropy) },
        { label: '$2^{\\text{entropy}}$', value: formatNumber(2 ** view.entropy) },
        { label: 'points holding 90% of $p$', value: String(holding) },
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
              colour={tk.tab2}
              labels={['point i']}
            />
          }
        />
        <ResponsiveChart className="min-w-0" aspect={1.25} build={buildCurve} />
      </div>
    </FigureFrame>
  )
}
