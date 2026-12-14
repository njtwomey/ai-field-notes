import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { linspace, toFlat } from 'omai-engine/tensor'

const SPAN = 2 * Math.PI
const X = toFlat(linspace(-SPAN, SPAN, 481))
const SIN = X.map(Math.sin)
const COS = X.map(Math.cos)
const REACH = 1.6

/**
 * The slope of sin x at each point is cos x. Top: sin x with its tangent line at x₀ and a secant to x₀ + h. Bottom:
 * cos x, with the tangent's slope and the secant's slope (the difference quotient) marked at x₀.
 */
export function SlopeOfSine() {
  const tokens = useTokens()
  // x₀ is set on the chart only, by dragging the vertical line on either panel.
  const { values, set } = useParams({ x0: 0.8, h: 1 })
  const { x0, h } = values
  const slope = Math.cos(x0)
  const dq = (Math.sin(x0 + h) - Math.sin(x0)) / h

  const segs = useMemo(() => {
    const tx = [x0 - REACH, x0 + REACH]
    const sx = [x0 - REACH, x0 + h + REACH]
    return {
      tangent: { x: tx, y: tx.map((u) => Math.sin(x0) + slope * (u - x0)) },
      secant: { x: sx, y: sx.map((u) => Math.sin(x0) + dq * (u - x0)) },
    }
  }, [x0, h, slope, dq])

  const buildTop = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'sin x', x: X, y: SIN, colour: tokens.fg },
            { name: 'tangent at x₀', ...segs.tangent, colour: tokens.tab1 },
            { name: 'secant x₀ to x₀ + h', ...segs.secant, colour: tokens.tab2, dash: 'dashed' },
          ]),
          points([
            { name: 'points', x: [x0, x0 + h], y: [Math.sin(x0), Math.sin(x0 + h)], colour: tokens.tab2, size: 7 },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'x (rad)', limits: [-SPAN, SPAN] },
          y: { label: 'sin x', limits: [-1.6, 1.6] },
          tooltip: 'axis',
        },
      ),
    [segs, x0, h, tokens],
  )
  const buildBottom = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'cos x', x: X, y: COS, colour: tokens.tab0 }]),
          points([
            { name: 'secant slope', x: [x0], y: [dq], colour: tokens.tab2, size: 8 },
            { name: 'tangent slope', x: [x0], y: [slope], colour: tokens.fg, size: 8 },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'x (rad)', limits: [-SPAN, SPAN] },
          y: { label: 'slope', limits: [-1.6, 1.6] },
          tooltip: 'axis',
        },
      ),
    [x0, dq, slope, tokens],
  )
  const line = (
    <DraggableLine
      colour={tokens.tab3}
      axis="x"
      value={x0}
      onChange={(v) => set({ x0: v })}
      min={-SPAN}
      max={SPAN}
      step={0.01}
      label="x₀"
    />
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The slope of sine is cosine"
      caption="Drag the vertical line to move $x_0$. Top: $\sin x$ with its tangent line at $x_0$ (orange) and the secant line through $x_0$ and $x_0 + h$ (dashed green). Bottom: $\cos x$, with two marks at $x_0$: the tangent's slope (ink), which always lies on the cosine curve, and the secant's slope (green), the difference quotient $(\sin(x_0 + h) - \sin x_0)/h$. Shrink $h$ and the green mark closes in on the ink one. The slope of $\sin$ is largest, 1, where $\sin$ crosses zero going up, and zero at its peaks and troughs, which is where $\cos$ is 1 and 0."
      controls={<NumberField label="step h" value={h} onChange={(v) => set({ h: v })} min={0.01} max={2} step={0.01} />}
      readouts={[
        { label: 'x₀', value: formatNumber(x0) },
        { label: 'tangent slope cos x₀', value: formatNumber(slope) },
        { label: 'secant slope', value: formatNumber(dq) },
        { label: 'difference', value: formatNumber(dq - slope) },
      ]}
    >
      <div className="flex flex-col gap-2">
        <ResponsiveChart aspect={2.6} narrowAspect={1.6} build={buildTop} overlay={line} />
        <ResponsiveChart aspect={2.6} narrowAspect={1.6} build={buildBottom} overlay={line} />
      </div>
    </FigureFrame>
  )
}
