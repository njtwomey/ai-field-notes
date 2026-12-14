import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines, points, vectorField, type FieldArrow } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggablePoints, FigureFrame, inBox, NumberField, ResponsiveChart, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'

type Vec2 = [number, number]
const RANGE: [number, number] = [-3, 3]
const ANCHOR: Vec2 = [0, 0]
const CIRCLE = Array.from({ length: 121 }, (_, i) => (2 * Math.PI * i) / 120)
// Arrow length per unit of gradient, so that the descent directions stay inside the plot.
const ARROW_SCALE = 0.25
const IN_PLOT = inBox(RANGE, RANGE)

const d2 = (u: Vec2, v: Vec2) => (u[0] - v[0]) ** 2 + (u[1] - v[1]) ** 2

function circle(r: number) {
  return { x: CIRCLE.map((t) => r * Math.cos(t)), y: CIRCLE.map((t) => r * Math.sin(t)) }
}

/**
 * One triplet in a 2-D embedding. The anchor sits at the origin; the positive and the negative are draggable. The two
 * circles split the plane into the hard, semi-hard and easy regions for the negative.
 */
export function TripletMargin() {
  const tk = useTokens()
  const [pos, setPos] = useState<Vec2>([1, 0.4])
  const [neg, setNeg] = useState<Vec2>([0.4, 1])
  const [alpha, setAlpha] = useState(1)
  const r = useMemo(() => {
    const dap = d2(ANCHOR, pos)
    const dan = d2(ANCHOR, neg)
    const loss = Math.max(0, dap - dan + alpha)
    const kind = dan < dap ? 'hard' : dan < dap + alpha ? 'semi-hard' : 'easy'
    // Gradient descent moves p along −∂L/∂p = 2(a − p) and n along −∂L/∂n = 2(n − a) while the triplet is active.
    const arrows: FieldArrow[] =
      loss > 0
        ? [
            {
              from: pos,
              to: [pos[0] + ARROW_SCALE * 2 * (ANCHOR[0] - pos[0]), pos[1] + ARROW_SCALE * 2 * (ANCHOR[1] - pos[1])],
              magnitude: 1,
            },
            {
              from: neg,
              to: [neg[0] + ARROW_SCALE * 2 * (neg[0] - ANCHOR[0]), neg[1] + ARROW_SCALE * 2 * (neg[1] - ANCHOR[1])],
              magnitude: 1,
            },
          ]
        : []
    return { dap, dan, loss, kind, inner: circle(Math.sqrt(dap)), outer: circle(Math.sqrt(dap + alpha)), arrows }
  }, [pos, neg, alpha])
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'hard boundary: d(a, n)² = d(a, p)²', ...r.inner, colour: tk.tab0, dash: 'dashed' },
            { name: 'margin boundary: d(a, n)² = d(a, p)² + α', ...r.outer, colour: tk.tab1, dash: 'dashed' },
          ]),
          points([
            { name: 'anchor', x: [ANCHOR[0]], y: [ANCHOR[1]], colour: tk.fg },
            { name: 'positive', x: [pos[0]], y: [pos[1]], colour: tk.tab0 },
            { name: 'negative', x: [neg[0]], y: [neg[1]], colour: tk.tab1 },
          ]),
          ...(r.arrows.length > 0 ? [vectorField(r.arrows, { colour: tk.fg, head: 10, width: 2 })] : []),
          points([
            {
              x: [pos[0], neg[0]],
              y: [pos[1], neg[1]],
              labels: ['positive', 'negative'],
              symbol: 'none',
              labelOffset: [6, -12],
              labelColour: tk.fg,
            },
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: 'embedding dimension 1', limits: RANGE },
          y: { label: 'embedding dimension 2', limits: RANGE },
        },
      ),
    [r, pos, neg, tk],
  )
  const copy = (p: readonly [number, number] | undefined): Vec2 | null => (p ? [p[0], p[1]] : null)
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Triplet loss: hard, semi-hard and easy negatives"
      caption="Drag the positive (blue) and the negative (orange); the anchor (ink) stays at the origin. Inside the inner dashed circle (blue) the negative is closer to the anchor than the positive is (hard). Between the circles it is farther, but by less than the margin $\alpha$ (semi-hard). Outside the outer dashed circle (orange) the triplet is satisfied and contributes no loss or gradient (easy). While the loss is positive, the ink arrows show the gradient-descent step: the positive moves toward the anchor and the negative moves directly away from it."
      controls={<NumberField label="margin α" value={alpha} onChange={setAlpha} min={0} max={3} step={0.1} />}
      readouts={[
        { label: 'd(a, p)²', value: formatNumber(r.dap) },
        { label: 'd(a, n)²', value: formatNumber(r.dan) },
        { label: 'loss', value: formatNumber(r.loss) },
        { label: 'negative is', value: r.kind },
      ]}
    >
      <div className="mx-auto max-w-lg">
        <ResponsiveChart
          square
          build={build}
          overlay={
            <>
              <DraggablePoints
                points={[pos]}
                constrain={IN_PLOT}
                colour={tk.tab0}
                labels={['positive']}
                onChange={(pts) => {
                  const p = copy(pts[0])
                  if (p) setPos(p)
                }}
              />
              <DraggablePoints
                points={[neg]}
                constrain={IN_PLOT}
                colour={tk.tab1}
                labels={['negative']}
                onChange={(pts) => {
                  const p = copy(pts[0])
                  if (p) setNeg(p)
                }}
              />
            </>
          }
        />
      </div>
    </FigureFrame>
  )
}
