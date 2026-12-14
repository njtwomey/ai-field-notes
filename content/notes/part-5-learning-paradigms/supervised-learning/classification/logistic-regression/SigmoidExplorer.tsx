import { useCallback, useMemo } from 'react'
import { cartesian, lines, referenceLines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { expit } from 'omai-engine/numerics/special'
import { linspace, toFlat } from 'omai-engine/tensor'

const X = toFlat(linspace(-6, 6, 121))
const snap = (v: number) => Number((Math.round(v / 0.1) * 0.1).toFixed(1))

export function SigmoidExplorer() {
  const t = useTokens()
  const { values, set } = useParams({ w: 1, b: 0 })
  const { w, b } = values
  const y = useMemo(() => toFlat(expit(X.map((xi) => w * xi + b))), [w, b])
  // The crossing point x = −b/w as a handle: dragging it sets b = −w·x. Undefined when w = 0 (no crossing). Shown
  // at the edge of the plot when the crossing lies beyond it.
  const crossing = Math.abs(w) > 1e-9 ? -b / w : undefined
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'σ(wx + b)', x: X, y, colour: t.tab0 }]),
          referenceLines({ y: [{ value: 0.5, label: '0.5' }] }, { colour: t.muted, dash: 'dashed' }),
        ],
        { figure: fig, x: { label: 'x', limits: [-6, 6] }, y: { label: 'P(y = 1 | x)', limits: [0, 1] } },
      ),
    [y, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The logistic function"
      caption="The weight sets the steepness. The bias shifts the point where the probability crosses 0.5, at $x = -b/w$. Drag the vertical dashed line to move that point; the bias follows."
      controls={
        <>
          <NumberField label="weight w" value={w} onChange={(v) => set({ w: v })} min={-4} max={4} step={0.1} />
          <NumberField label="bias b" value={b} onChange={(v) => set({ b: v })} min={-4} max={4} step={0.1} />
        </>
      }
    >
      <ResponsiveChart
        aspect={720 / 260}
        narrowAspect={1.4}
        build={build}
        overlay={
          crossing !== undefined ? (
            <DraggableLine
              colour={t.tab1}
              axis="x"
              value={Math.min(Math.max(crossing, -6), 6)}
              min={-6}
              max={6}
              label="P = 0.5"
              onChange={(at) => set({ b: snap(Math.min(Math.max(-w * at, -4), 4)) })}
            />
          ) : undefined
        }
      />
    </FigureFrame>
  )
}
