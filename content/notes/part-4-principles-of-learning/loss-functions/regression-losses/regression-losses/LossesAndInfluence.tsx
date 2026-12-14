import { useCallback, useMemo } from 'react'
import { grad } from 'omai-engine/autodiff'
import { huber, logCosh, mae, mse, pinball } from 'omai-engine/losses'
import { brentq } from 'omai-engine/numerics/roots'
import { linspace, mul, sum, tensor, toFlat, type Value } from 'omai-engine/tensor'
import { cartesian, type Curve, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'

const R = toFlat(linspace(-4, 4, 321))
const DATA = [1, 2, 3, 6, 18]
const NONE = { reduction: 'none' } as const

/** A loss of the residual r = y − ŷ, elementwise: the engine's loss with prediction 0 and target r. */
type Loss = (r: Value) => Value
const zeroLike = (r: Value) => mul(r, 0)

/** The losses for a Huber threshold δ and a quantile level τ, in the order of their palette slots. */
function family(delta: number, tau: number): { name: string; loss: Loss }[] {
  return [
    { name: 'squared ½r²', loss: (r) => mul(mse(zeroLike(r), r, NONE), 0.5) },
    { name: 'absolute |r|', loss: (r) => mae(zeroLike(r), r, NONE) },
    { name: 'Huber', loss: (r) => huber(zeroLike(r), r, { ...NONE, delta }) },
    { name: 'log-cosh', loss: (r) => logCosh(zeroLike(r), r, NONE) },
    { name: 'quantile (pinball)', loss: (r) => pinball(zeroLike(r), r, { ...NONE, tau }) },
  ]
}

/** The influence function ψ(r) = dloss/dr at each residual, by differentiating the summed elementwise loss. */
const influenceOf = (loss: Loss, residuals: readonly number[]) =>
  toFlat(grad((r: Value) => sum(loss(r)))(tensor(residuals)))

/** The M-estimate of a constant: the root θ of Σψ(yᵢ − θ) = 0, which decreases in θ. */
const mEstimate = (loss: Loss) =>
  brentq(
    (theta) =>
      influenceOf(
        loss,
        DATA.map((y) => y - theta),
      ).reduce((a, b) => a + b, 0),
    -100,
    100,
  ).root

/** Regression losses as functions of the residual, and their derivatives (influence functions). */
export function LossesAndInfluence() {
  const t = useTokens()
  const { values, set } = useParams({ delta: 1, tau: 0.7 })
  const losses = useMemo(() => family(values.delta, values.tau), [values.delta, values.tau])
  const [lossCurves, influenceCurves] = useMemo((): [Curve[], Curve[]] => {
    const slots = [t.tab0, t.tab1, t.tab2, t.tab3, t.tab4]
    return [
      losses.map((l, i) => ({ name: l.name, x: R, y: toFlat(l.loss(tensor(R))), colour: slots[i], width: 2 })),
      losses.map((l, i) => ({ name: l.name, x: R, y: influenceOf(l.loss, R), colour: slots[i], width: 2 })),
    ]
  }, [losses, t])

  const sorted = [...DATA].sort((a, b) => a - b)
  const mean = DATA.reduce((a, b) => a + b, 0) / DATA.length
  const huberFit = useMemo(() => mEstimate(losses[2].loss), [losses])
  const logCoshFit = useMemo(() => mEstimate(losses[3].loss), [losses])
  const quantile = sorted[Math.max(0, Math.ceil(DATA.length * values.tau - 1e-9) - 1)]

  const buildLosses = useCallback(
    (fig: Figure) =>
      cartesian([lines(lossCurves)], {
        figure: fig,
        x: { label: 'residual r', limits: [-4, 4] },
        y: { label: 'loss', limits: [0, 4] },
      }),
    [lossCurves],
  )
  const buildInfluence = useCallback(
    (fig: Figure) =>
      cartesian([lines(influenceCurves)], {
        figure: fig,
        x: { label: 'residual r', limits: [-4, 4] },
        y: { label: 'ψ(r) = dloss/dr', limits: [-3, 3] },
      }),
    [influenceCurves],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Regression losses and their influence functions"
      caption="Left: each loss as a function of the residual $r = y - \hat{y}$. Right: its derivative $\psi(r)$, the pull that one residual exerts on the fit. The squared loss (blue) pulls in proportion to the residual, so one outlier can drag the fit anywhere. The absolute (orange), Huber (green), log-cosh (yellow) and quantile (pink) losses have bounded pull. The readouts give the constant that minimises each loss on the five values 1, 2, 3, 6, 18."
      controls={
        <>
          <NumberField
            label="Huber threshold δ"
            value={values.delta}
            onChange={(v) => set({ delta: v })}
            min={0.2}
            max={3}
            step={0.1}
          />
          <NumberField
            label="quantile level τ"
            value={values.tau}
            onChange={(v) => set({ tau: v })}
            min={0.05}
            max={0.95}
            step={0.05}
          />
        </>
      }
      readouts={[
        { label: 'squared → mean', value: formatNumber(mean) },
        { label: 'absolute → median', value: formatNumber(sorted[2]) },
        { label: 'Huber', value: formatNumber(huberFit) },
        { label: 'log-cosh', value: formatNumber(logCoshFit) },
        { label: 'quantile τ', value: formatNumber(quantile) },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={720 / 320} narrowAspect={350 / 320} build={buildLosses} />
        <ResponsiveChart className="min-w-0" aspect={720 / 320} narrowAspect={350 / 320} build={buildInfluence} />
      </div>
    </FigureFrame>
  )
}
