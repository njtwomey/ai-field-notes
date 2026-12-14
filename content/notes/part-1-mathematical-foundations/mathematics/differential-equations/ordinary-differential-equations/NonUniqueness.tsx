import { useCallback, useMemo } from 'react'
import { cartesian, type Curve, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { linspace, toFlat } from 'omai-engine/tensor'

const T = toFlat(linspace(0, 4, 161))
const FAMILY = [0.5, 1.5, 2.5, 3.5]

/** x(t) = 0 until time c, then (t − c)²/4: every such curve solves ẋ = √x with x(0) = 0. */
const solution = (c: number) => T.map((t) => (t <= c ? 0 : (t - c) ** 2 / 4))

export function NonUniqueness() {
  const tk = useTokens()
  const { values, set } = useParams({ c: 1 })
  const { c } = values
  const setC = useCallback((v: number) => set({ c: v }), [set])
  const curves = useMemo<Curve[]>(
    () => [
      ...FAMILY.map((f): Curve => ({ name: 'other solutions', x: T, y: solution(f), colour: tk.muted })),
      { name: 'x(t) = 0', x: T, y: T.map(() => 0), colour: tk.tab1, dash: 'dashed' },
      { name: 'solution leaving 0 at t = c', x: T, y: solution(c), colour: tk.tab0 },
    ],
    [c, tk],
  )
  const build = useCallback(
    (fig: Figure) =>
      cartesian([lines(curves)], {
        figure: fig,
        x: { label: 't', limits: [0, 4] },
        y: { label: 'x', limits: [-0.2, 4] },
      }),
    [curves],
  )
  const t = 3
  const x = t <= c ? 0 : (t - c) ** 2 / 4
  return (
    <FigureFrame
      title="Many solutions from one initial value"
      width="fill"
      height="auto"
      controls={<NumberField label="departure time c" value={c} onChange={setC} min={0} max={4} step={0.05} />}
      readouts={[
        { label: 'x(3)', value: formatNumber(x) },
        { label: 'ẋ(3)', value: formatNumber(t <= c ? 0 : (t - c) / 2) },
        { label: '√x(3)', value: formatNumber(Math.sqrt(x)) },
      ]}
      caption="Every curve here satisfies $\dot x = \sqrt{x}$ and starts at $x(0) = 0$. The solution may rest at 0 for any length of time $c$ and then leave along $(t - c)^2/4$. Drag the vertical line, or use the slider, to choose $c$. The right side $\sqrt{x}$ has an infinite slope at $x = 0$, so it is not Lipschitz there and uniqueness fails."
    >
      <ResponsiveChart
        aspect={2.1}
        narrowAspect={1.3}
        build={build}
        overlay={
          <DraggableLine colour={tk.tab2} axis="x" value={c} onChange={setC} min={0} max={4} step={0.05} label="c" />
        }
      />
    </FigureFrame>
  )
}
