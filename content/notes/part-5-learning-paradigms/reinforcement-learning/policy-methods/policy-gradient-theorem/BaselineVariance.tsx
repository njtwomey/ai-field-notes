import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import { extentOf, type Figure, niceRange, padRange, type Range, unionRange } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { linspace, toFlat } from 'omai-engine/tensor'

const LOGITS = [0, 0.5, 1]
const BASE_MEANS = [1, 2, 3]
const NOISE_SD = 0.5
const B = toFlat(linspace(-4, 10, 281))

const PI = (() => {
  const e = LOGITS.map(Math.exp)
  const z = e.reduce((a, b) => a + b, 0)
  return e.map((v) => v / z)
})()
/** ‖∇θ log π(a)‖² = ‖e_a − π‖² for a softmax policy. */
const SCORE_SQ = PI.map((p) => 1 - 2 * p + PI.reduce((acc, q) => acc + q * q, 0))

/**
 * Exact variance of the one-sample REINFORCE estimate (R − b) ∇θ log π(a) for a three-action softmax policy, summed
 * over the three components of θ, as a function of the baseline b.
 */
function totalVariance(means: number[], b: number): number {
  const second = PI.reduce((acc, p, a) => acc + p * ((means[a] - b) ** 2 + NOISE_SD ** 2) * SCORE_SQ[a], 0)
  // The mean gradient Σ π_a μ_a (e_a − π) does not depend on b.
  const grad = PI.map((pj, j) => PI.reduce((acc, p, a) => acc + p * means[a] * ((a === j ? 1 : 0) - pj), 0))
  return second - grad.reduce((acc, g) => acc + g * g, 0)
}

/** A y range that only grows (aifn's `hold: 'union'`). */
function useHeldRange(fit: Range): Range {
  const [held, setHeld] = useState<Range>(fit)
  const next = unionRange([held, fit]) ?? fit
  if (next[0] !== held[0] || next[1] !== held[1]) setHeld(next)
  return next
}

const snap = (v: number) => Number((Math.round(v / 0.05) * 0.05).toFixed(2))

/** How a baseline changes the variance, but not the mean, of the REINFORCE gradient estimate. */
export function BaselineVariance() {
  const tokens = useTokens()
  const { values, set } = useParams({ baseline: 0, offset: 0 })
  const means = useMemo(() => BASE_MEANS.map((m) => m + values.offset), [values.offset])
  const value = PI.reduce((acc, p, a) => acc + p * means[a], 0)
  // Setting d var / db = 0 gives the variance-minimising constant baseline: an average of rewards weighted by ‖score‖².
  const best =
    PI.reduce((acc, p, a) => acc + p * SCORE_SQ[a] * means[a], 0) / PI.reduce((acc, p, a) => acc + p * SCORE_SQ[a], 0)

  const curve = useMemo(() => B.map((b) => totalVariance(means, b)), [means])
  const yRange = useHeldRange(niceRange(padRange(extentOf([0, ...curve]) ?? [0, 1], 0.04)))

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'variance of the estimate', x: B, y: curve, colour: tokens.tab0 }]),
          points([
            { name: 'b = V(π)', x: [value], y: [totalVariance(means, value)], colour: tokens.tab1 },
            {
              name: 'variance-minimising b',
              x: [best],
              y: [totalVariance(means, best)],
              colour: tokens.fg,
              symbol: 'diamond',
              size: 12,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'baseline b', limits: [-4, 10] },
          y: { label: 'variance (sum over θ)', limits: [0, yRange[1]] },
        },
      ),
    [curve, means, value, best, yRange, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A baseline changes the variance, not the mean"
      caption="A softmax policy over three actions with probabilities 0.19, 0.31 and 0.51 (logits 0, 0.5, 1). Action a pays its mean reward plus Gaussian noise of standard deviation 0.5. The curve is the exact variance of the one-sample REINFORCE estimate (R − b) ∇θ log π(a), summed over the three parameters, as a function of the baseline b; its mean is the same for every b. Drag the vertical line to move the baseline. Adding a constant to every reward leaves the true gradient unchanged but, with b = 0, inflates the variance; a baseline near V(π) removes the offset. The diamond marks the variance-minimising constant, a weighted average of the rewards close to V(π)."
      controls={
        <>
          <NumberField
            label="baseline b"
            value={values.baseline}
            onChange={(v) => set({ baseline: v })}
            min={-4}
            max={10}
            step={0.05}
          />
          <NumberField
            label="constant added to every reward"
            value={values.offset}
            onChange={(v) => set({ offset: v })}
            min={0}
            max={5}
            step={0.1}
          />
        </>
      }
      readouts={[
        { label: 'variance at b', value: formatNumber(totalVariance(means, values.baseline)) },
        { label: 'variance at b = 0', value: formatNumber(totalVariance(means, 0)) },
        { label: 'V(π)', value: formatNumber(value) },
        { label: 'best constant b', value: formatNumber(best) },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 280}
        narrowAspect={1.4}
        build={build}
        overlay={
          <DraggableLine
            axis="x"
            value={values.baseline}
            onChange={(v) => set({ baseline: snap(v) })}
            min={-4}
            max={10}
            step={0.05}
            label="b"
          />
        }
      />
    </FigureFrame>
  )
}
