import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { grad } from 'omai-engine/autodiff'
import { focal } from 'omai-engine/losses'
import { logit } from 'omai-engine/numerics/special'
import { linspace, sum, tensor, toFlat, type Value } from 'omai-engine/tensor'

const PT = toFlat(linspace(0.005, 0.995, 200))
const PT_STEP = 0.001
const snapPt = (v: number) => Number((Math.round(Math.min(0.99, Math.max(0.01, v)) / PT_STEP) * PT_STEP).toFixed(3))

/**
 * Focal loss −(1 − p)^γ log p of the true class (target 1) at the probabilities ps, and the size of its derivative with
 * respect to the logit, from the engine's sigmoid focal loss and autodiff. γ = 0 is cross-entropy.
 */
function focalCurves(ps: readonly number[], gamma: number): { loss: number[]; gradient: number[] } {
  const z = toFlat(logit(ps))
  const ones = ps.map(() => 1)
  const of = (v: Value) => focal(v, ones, { alpha: -1, gamma, reduction: 'none' })
  return {
    loss: toFlat(of(tensor(z))),
    gradient: toFlat(grad((v: Value) => sum(of(v)))(tensor(z))).map(Math.abs),
  }
}

const CROSS_ENTROPY = focalCurves(PT, 0)

/** Cross-entropy and focal loss, and their gradients with respect to the logit, against the true-class probability. */
export function FocalLossCurves() {
  const t = useTokens()
  const { values, set } = useParams({ gamma: 2, pt: 0.9 })
  const curves = useMemo(() => focalCurves(PT, values.gamma), [values.gamma])
  const at = useMemo(() => ({ ce: focalCurves([values.pt], 0), fl: focalCurves([values.pt], values.gamma) }), [values])
  const lossRatio = at.fl.loss[0] / at.ce.loss[0]
  const gradRatio = at.fl.gradient[0] / at.ce.gradient[0]

  const buildLoss = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'cross-entropy ($\\gamma = 0$)', x: PT, y: CROSS_ENTROPY.loss, colour: t.tab0 },
            { name: 'focal loss', x: PT, y: curves.loss, colour: t.tab1 },
          ]),
        ],
        { figure: fig, x: { label: '$p_t$', limits: [0, 1] }, y: { label: 'loss', limits: [0, 5] } },
      ),
    [curves, t],
  )
  const buildGrad = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'cross-entropy ($\\gamma = 0$)', x: PT, y: CROSS_ENTROPY.gradient, colour: t.tab0 },
            { name: 'focal loss', x: PT, y: curves.gradient, colour: t.tab1 },
          ]),
        ],
        {
          figure: fig,
          x: { label: '$p_t$', limits: [0, 1] },
          y: { label: '$|\\partial \\text{loss} / \\partial \\text{logit}|$', limits: [0, 1.2] },
        },
      ),
    [curves, t],
  )
  const handle = (
    <DraggableLine
      colour={t.tab2}
      axis="x"
      value={values.pt}
      min={0.01}
      max={0.99}
      step={PT_STEP}
      label="$p_t$"
      onChange={(v) => set({ pt: snapPt(v) })}
    />
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Focal loss down-weights easy examples"
      caption="Left: loss against $p_t$, the probability the model gives the true class. Right: the size of the gradient with respect to the logit. Drag the vertical line to an example's $p_t$; the readout gives the factor by which focal loss scales its loss and its gradient relative to cross-entropy. Well-classified examples ($p_t$ near 1) are suppressed by roughly $(1 - p_t)^\gamma$; badly classified ones keep most of their gradient."
      controls={
        <>
          <NumberField
            label="focusing parameter $\gamma$"
            value={values.gamma}
            onChange={(v) => set({ gamma: v })}
            min={0}
            max={5}
            step={0.1}
          />
          <NumberField
            label="true-class probability $p_t$"
            value={values.pt}
            onChange={(v) => set({ pt: v })}
            min={0.01}
            max={0.99}
            step={PT_STEP}
          />
        </>
      }
      readouts={[
        { label: 'loss factor $(1 - p_t)^\\gamma$', value: formatNumber(lossRatio) },
        { label: 'loss reduced by', value: `${formatNumber(1 / lossRatio)}×` },
        { label: 'gradient factor', value: formatNumber(gradRatio) },
        { label: 'gradient reduced by', value: `${formatNumber(1 / gradRatio)}×` },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          aspect={720 / 280}
          narrowAspect={350 / 280}
          build={buildLoss}
          overlay={handle}
        />
        <ResponsiveChart
          className="min-w-0"
          aspect={720 / 280}
          narrowAspect={350 / 280}
          build={buildGrad}
          overlay={handle}
        />
      </div>
    </FigureFrame>
  )
}
