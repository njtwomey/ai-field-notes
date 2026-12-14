import { useCallback, useMemo } from 'react'
import palette from '@design/palette.json'
import { cartesian, heatmap, lines, points } from 'omai-render/charts'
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
import { integratedGradients, pathRule, targetGradient } from 'omai-engine/explain'
import { expit } from 'omai-engine/numerics/special'
import { add, linspace, mul, sub, take, tensor, toFlat, type Value } from 'omai-engine/tensor'

// A small nonlinear model with an interaction term: f(x) = σ(2 x₁ + x₂ + 1.5 x₁ x₂ − 1), on rows x of shape [n, 2].
function model(x: Value): Value {
  const a = take(x, [0], 1)
  const b = take(x, [1], 1)
  return expit(sub(add(add(mul(2, a), b), mul(1.5, mul(a, b))), 1))
}
const f = (x1: number, x2: number) => toFlat(model(tensor([[x1, x2]])))[0]

const LO = -2
const HI = 2
const STEP = 0.05
const AXIS = toFlat(linspace(LO, HI, 41))
const GRID = (() => {
  const z = toFlat(model(tensor(AXIS.flatMap((y) => AXIS.map((x) => [x, y])))))
  return AXIS.map((_, r) => z.slice(r * AXIS.length, (r + 1) * AXIS.length))
})()
const snap = (v: number) => Number((Math.round(Math.min(HI, Math.max(LO, v)) / STEP) * STEP).toFixed(2))

/**
 * Integrated gradients along the straight line from a baseline to an input, approximated by a midpoint Riemann sum.
 * The input and the baseline are draggable; the readouts compare the attributions' sum with f(x) − f(baseline).
 */
export function IntegratedGradients() {
  const t = useTokens()
  const { values, set } = useParams({ steps: 8, x1: 1.5, x2: 1, b1: 0, b2: 0 })
  const { steps, x1, x2, b1, b2 } = values

  // The midpoint rule; with one step it is the one-point Gauss–Legendre rule (the same node, at the middle).
  const ig = useMemo(() => {
    const method = steps === 1 ? 'gausslegendre' : 'riemann_middle'
    const r = integratedGradients(model, [[x1, x2]], { baseline: [b1, b2], nSteps: steps, method })
    const [a1, a2] = toFlat(r.attributions)
    const { alphas } = pathRule(method, steps)
    return { a1, a2, px: alphas.map((a) => b1 + a * (x1 - b1)), py: alphas.map((a) => b2 + a * (x2 - b2)) }
  }, [x1, x2, b1, b2, steps])

  const [g1, g2] = toFlat(targetGradient(model, tensor([[x1, x2]]), 0))
  const gxi1 = (x1 - b1) * g1
  const gxi2 = (x2 - b2) * g2
  const delta = f(x1, x2) - f(b1, b2)

  const surface = useMemo(
    () => heatmap(GRID, { x: AXIS, y: AXIS, ramp: palette.sequential, range: [0, 1], label: '$f(\\mathbf{x})$' }),
    [],
  )
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          surface,
          lines([{ name: 'path', x: [b1, x1], y: [b2, x2], colour: t.tab0 }]),
          points([{ name: 'Riemann points', x: ig.px, y: ig.py, colour: t.tab1, size: 6 }]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: '$x_1$', limits: [LO, HI] },
          y: { label: '$x_2$', limits: [LO, HI] },
        },
      ),
    [surface, b1, b2, x1, x2, ig, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Integrated gradients on a two-feature model"
      purpose="Drag the input and the baseline and change the number of Riemann steps to see how integrated gradients split the change in output between the two features."
      caption="The background is the model output $f(\mathbf{x}) = \sigma(2x_1 + x_2 + 1.5x_1x_2 - 1)$. Drag the input (green) and the baseline $\mathbf{x}'$ (pink). Integrated gradients average the gradient at the Riemann points (orange) along the straight path (blue) and multiply by the displacement. Their sum approaches $f(\mathbf{x}) - f(\mathbf{x}')$ as the number of steps $m$ grows. Gradient $\times\, (\mathbf{x} - \mathbf{x}')$ uses only the gradient at the input, so it misses most of the change when the input sits where the sigmoid has flattened."
      controls={
        <>
          <NumberField
            label="Riemann steps $m$"
            value={steps}
            onChange={(v) => set({ steps: v })}
            min={1}
            max={64}
            step={1}
            integer
          />
          <NumberField label="input $x_1$" value={x1} onChange={(v) => set({ x1: v })} min={LO} max={HI} step={STEP} />
          <NumberField label="input $x_2$" value={x2} onChange={(v) => set({ x2: v })} min={LO} max={HI} step={STEP} />
          <NumberField
            label="baseline $x'_1$"
            value={b1}
            onChange={(v) => set({ b1: v })}
            min={LO}
            max={HI}
            step={STEP}
          />
          <NumberField
            label="baseline $x'_2$"
            value={b2}
            onChange={(v) => set({ b2: v })}
            min={LO}
            max={HI}
            step={STEP}
          />
        </>
      }
      readouts={[
        { label: 'f(x) − f(x′)', value: formatNumber(delta) },
        { label: 'IG₁, IG₂', value: `${formatNumber(ig.a1)}, ${formatNumber(ig.a2)}` },
        { label: 'IG₁ + IG₂', value: formatNumber(ig.a1 + ig.a2) },
        { label: 'gradient × (x − x′), summed', value: formatNumber(gxi1 + gxi2) },
      ]}
    >
      <div className="mx-auto w-full max-w-xl">
        <ResponsiveChart
          square
          build={build}
          overlay={
            <>
              <DraggablePoints
                points={[[x1, x2]]}
                constrain={inBox([LO, HI], [LO, HI])}
                onChange={(pts) => {
                  const p = pts[0]
                  if (p) set({ x1: snap(p[0]), x2: snap(p[1]) })
                }}
                colour={t.tab2}
                labels={['input x']}
              />
              <DraggablePoints
                points={[[b1, b2]]}
                constrain={inBox([LO, HI], [LO, HI])}
                onChange={(pts) => {
                  const p = pts[0]
                  if (p) set({ b1: snap(p[0]), b2: snap(p[1]) })
                }}
                colour={t.tab4}
                labels={['baseline']}
              />
            </>
          }
        />
      </div>
    </FigureFrame>
  )
}
