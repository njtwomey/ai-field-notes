import { useCallback, useMemo } from 'react'
import { bars, cartesian, points, polygons, vectorField } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggablePoints, FigureFrame, inBox, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'

const SUBSETS = ['∅', '{1}', '{2}', '{1, 2}']
const snap = (v: number) => Number((Math.round(v / 0.01) * 0.01).toFixed(2))

/**
 * A ground set of two items, each a vector b_i whose length is its quality and whose direction is its features. The
 * L-ensemble L = BᵀB gives each subset probability det(L_S) / det(L + I): the empty set 1, a single item its squared
 * length, the pair the squared area of the parallelogram the two vectors span.
 */
export function SubsetVolume() {
  const tk = useTokens()
  const { values: state, set } = useParams({ b1x: 1.1, b1y: 0.2, b2x: 0.5, b2y: 1.0 })
  const { b1x, b1y, b2x, b2y } = state

  const { area, dpp, m1, m2, indep, cos } = useMemo(() => {
    const l11 = b1x * b1x + b1y * b1y
    const l22 = b2x * b2x + b2y * b2y
    const l12 = b1x * b2x + b1y * b2y
    const area = b1x * b2y - b1y * b2x
    const z = (l11 + 1) * (l22 + 1) - l12 * l12
    const dpp = [1 / z, l11 / z, l22 / z, (area * area) / z]
    const m1 = dpp[1] + dpp[3]
    const m2 = dpp[2] + dpp[3]
    const indep = [(1 - m1) * (1 - m2), m1 * (1 - m2), (1 - m1) * m2, m1 * m2]
    return { area, dpp, m1, m2, indep, cos: l12 / Math.sqrt(l11 * l22) }
  }, [b1x, b1y, b2x, b2y])

  const vectorLayers = useMemo(
    () => [
      polygons([
        {
          points: [
            [0, 0],
            [b1x, b1y],
            [b1x + b2x, b1y + b2y],
            [b2x, b2y],
          ],
          colour: tk.tab0,
          opacity: 0.18,
          edges: false,
        },
      ]),
      vectorField([{ from: [0, 0], to: [b1x, b1y], magnitude: 1 }], { colour: tk.tab0, width: 2, head: 10 }),
      vectorField([{ from: [0, 0], to: [b2x, b2y], magnitude: 1 }], { colour: tk.tab1, width: 2, head: 10 }),
      points([{ x: [b1x, b2x], y: [b1y, b2y], symbol: 'none', labels: ['b₁', 'b₂'], labelOffset: [8, -10] }]),
    ],
    [b1x, b1y, b2x, b2y, tk],
  )
  const buildVectors = useCallback(
    (fig: Figure) =>
      cartesian(vectorLayers, {
        figure: fig,
        aspect: 'equal',
        x: { label: 'feature 1', limits: [-2.2, 2.2] },
        y: { label: 'feature 2', limits: [-2.2, 2.2] },
      }),
    [vectorLayers],
  )
  const buildBars = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          bars(SUBSETS, [
            { name: 'DPP', values: dpp, colour: tk.tab0 },
            { name: 'independent, same marginals', values: indep, colour: tk.muted },
          ]),
        ],
        { figure: fig, x: { label: 'subset S' }, y: { label: 'P(Y = S)', limits: [0, 1] } },
      ),
    [dpp, indep, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Probability as squared volume"
      caption="Two items, each a vector: its length is the item's quality and its direction its features. Drag either tip. A determinantal point process with $L = B^\top B$ gives the pair $\{1, 2\}$ probability proportional to the squared area of the shaded parallelogram, so two similar items (nearly parallel vectors) rarely appear together however good each is. The second bars are independent items with the same inclusion probabilities: the pair is always less likely under the DPP, never more."
      readouts={[
        { label: 'cos angle', value: formatNumber(cos) },
        { label: 'det L = area²', value: formatNumber(area * area) },
        { label: 'P(both) DPP', value: formatNumber(dpp[3]) },
        { label: 'P(1) P(2)', value: formatNumber(m1 * m2) },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart
          square
          build={buildVectors}
          overlay={
            <DraggablePoints
              points={[
                [b1x, b1y],
                [b2x, b2y],
              ]}
              labels={['b₁', 'b₂']}
              colour={(i) => (i === 0 ? tk.tab0 : tk.tab1)}
              constrain={inBox([-1.5, 1.5], [-1.5, 1.5])}
              onChange={(pts) => {
                const [p, q] = pts
                if (p && q) set({ b1x: snap(p[0]), b1y: snap(p[1]), b2x: snap(q[0]), b2y: snap(q[1]) })
              }}
            />
          }
        />
        <ResponsiveChart aspect={1.17} narrowAspect={1.4} build={buildBars} />
      </div>
    </FigureFrame>
  )
}
