import { useCallback, useMemo } from 'react'
import palette from '@design/palette.json'
import { cartesian, heatmap, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggablePoints, FigureFrame, inBox, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { gateCurve, unitGrid, unitOutputs, VARIANTS, type Variant } from '../_shared/glu-units'

const A_MAX = 4
const B_MAX = 3
const AS = Array.from({ length: 81 }, (_, i) => -A_MAX + (i * 2 * A_MAX) / 80)
const BS = Array.from({ length: 61 }, (_, i) => -B_MAX + (i * 2 * B_MAX) / 60)
const snap = (v: number) => Math.round(v * 10) / 10

/** One hidden unit of a gated feed-forward layer: its output over the gate and linear pre-activations. */
export function GatedUnits() {
  const tk = useTokens()
  const { values, set } = useParams({ variant: 'swiglu' as Variant, a: 2, b: 1.5 })
  const grid = useMemo(() => unitGrid(values.variant, AS, BS), [values.variant])
  // A symmetric colour range per variant, so that weak gates (the sigmoid) still show their shape.
  const zMax = useMemo(() => Math.max(...grid.flat().map(Math.abs)), [grid])
  const output = unitOutputs(values.variant, [values.a], [values.b])[0] ?? 0
  const gate = gateCurve(values.variant, [values.a])[0] ?? 0
  const diverging = useMemo(
    () => [...palette.diverging.negative, palette.diverging.midpoint[tk.mode], ...palette.diverging.positive],
    [tk.mode],
  )

  const surface = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          heatmap(grid, {
            x: AS,
            y: BS,
            ramp: diverging,
            centre: 0,
            range: [-zMax, zMax],
            label: 'unit output',
          }),
        ],
        {
          figure: fig,
          x: { label: 'gate pre-activation $a$', limits: [-A_MAX, A_MAX] },
          y: { label: 'linear value $b$', limits: [-B_MAX, B_MAX] },
        },
      ),
    [grid, zMax, diverging],
  )

  const curves = useCallback(
    (fig: Figure) => {
      const others = VARIANTS.filter((v) => v.value !== values.variant && v.value !== 'reglu')
      return cartesian(
        [
          lines([
            ...others.map((v) => ({
              name: v.label,
              x: AS,
              y: gateCurve(v.value, AS),
              colour: tk.muted,
              width: 1,
            })),
            { name: 'selected gate $\\phi(a)$', x: AS, y: gateCurve(values.variant, AS), colour: tk.tab0, width: 2.5 },
          ]),
          points([{ name: '$a$', x: [values.a], y: [gate], colour: tk.fg, symbol: 'diamond', size: 10 }]),
        ],
        {
          figure: fig,
          x: { label: 'gate pre-activation $a$', limits: [-A_MAX, A_MAX] },
          y: { label: '$\\phi(a)$', limits: [-2.5, 4] },
        },
      )
    },
    [values.variant, values.a, gate, tk],
  )

  const ungated = values.variant === 'relu'
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="One hidden unit of a gated feed-forward layer"
      purpose="Choose a gate and drag the point to see how a gated unit's output depends on both of its pre-activations."
      caption="Left: the output of one hidden unit over its gate pre-activation $a = \mathbf{x} \cdot \mathbf{w}$ and its linear value $b = \mathbf{x} \cdot \mathbf{v}$, red positive and blue negative. A ReLU unit has no linear value, so its output depends on $a$ alone and is constant along $b$. A gated unit multiplies the gate $\phi(a)$ by $b$, so its sign and size follow $b$ wherever the gate is open, and the bilinear unit is the product $ab$ everywhere. Drag the point to read one unit's output. Right: the gate functions, the selected one in colour; ReGLU's gate is the ReLU."
      controls={
        <Select
          label="feed-forward unit"
          value={values.variant}
          options={VARIANTS}
          onChange={(v) => set({ variant: v })}
        />
      }
      readouts={[
        { label: '$a$', value: formatNumber(values.a) },
        { label: '$b$', value: ungated ? 'not used' : formatNumber(values.b) },
        { label: '$\\phi(a)$', value: formatNumber(gate) },
        { label: 'unit output', value: formatNumber(output) },
      ]}
    >
      <div className="grid gap-4 lg:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          aspect={1.25}
          build={surface}
          overlay={
            <DraggablePoints
              points={[[values.a, values.b]]}
              constrain={inBox([-A_MAX, A_MAX], [-B_MAX, B_MAX])}
              onChange={(pts) => {
                const p = pts[0]
                if (p) set({ a: snap(p[0]), b: snap(p[1]) })
              }}
              colour={tk.tab1}
              labels={['hidden unit (a, b)']}
            />
          }
        />
        <ResponsiveChart className="min-w-0" aspect={1.25} build={curves} />
      </div>
    </FigureFrame>
  )
}
