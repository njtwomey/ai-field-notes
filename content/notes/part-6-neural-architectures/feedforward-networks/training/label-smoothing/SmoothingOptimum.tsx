import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { crossEntropy } from 'omai-engine/losses'
import { fromStorage, toFlat } from 'omai-engine/tensor'

const GAPS = Array.from({ length: 141 }, (_, i) => -2 + i / 10)
const EPSILONS = Array.from({ length: 100 }, (_, i) => 0.005 + (0.495 * i) / 99)

/** The loss at logit gap Δ: the true class's logit is Δ and the K − 1 others are 0, under targets smoothed by ε. */
function lossCurve(k: number, epsilon: number): number[] {
  const n = GAPS.length
  const logits = new Float64Array(n * k)
  GAPS.forEach((d, i) => {
    logits[i * k] = d
  })
  const loss = crossEntropy(fromStorage(logits, [n, k], 'float64'), new Array<number>(n).fill(0), {
    labelSmoothing: epsilon,
    reduction: 'none',
  })
  return Array.from(toFlat(loss), Number)
}

/** The gap at which the smoothed loss is smallest: log of the ratio of the true target to a wrong one. */
const bestGap = (k: number, epsilon: number) => Math.log(1 + (k * (1 - epsilon)) / epsilon)

/** The smoothed cross-entropy against the logit gap, and the gap it settles at as ε changes. */
export function SmoothingOptimum() {
  const t = useTokens()
  const { values, set } = useParams({ k: 3, epsilon: 0.1 })
  const { k, epsilon } = values

  const plain = useMemo(() => lossCurve(k, 0), [k])
  const smoothed = useMemo(() => lossCurve(k, epsilon), [k, epsilon])
  const gap = bestGap(k, epsilon)
  const onTrue = 1 - epsilon + epsilon / k
  const onOther = epsilon / k
  const floor = -(onTrue * Math.log(onTrue) + (k - 1) * onOther * Math.log(onOther))
  const gaps = useMemo(() => EPSILONS.map((e) => bestGap(k, e)), [k])
  const top = Math.max(...smoothed, ...plain.slice(0, 40))

  const buildLoss = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'one-hot target ($\\epsilon = 0$)', x: GAPS, y: plain, colour: t.tab0 },
            { name: `smoothed ($\\epsilon = ${formatNumber(epsilon)}$)`, x: GAPS, y: smoothed, colour: t.tab1 },
          ]),
          points([{ name: 'minimum', x: [gap], y: [floor], colour: t.fg, symbol: 'diamond', size: 10 }]),
        ],
        {
          figure: fig,
          x: { label: 'logit gap $\\Delta = z_{\\mathrm{true}} - z_{\\mathrm{other}}$', limits: [-2, 12] },
          y: { label: 'cross-entropy (nats)', limits: [0, Math.min(top, 4)] },
        },
      ),
    [plain, smoothed, gap, floor, epsilon, top, t],
  )

  const buildGap = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'optimal gap $\\Delta^*$', x: EPSILONS, y: gaps, colour: t.tab1 }]),
          points([{ name: 'current $\\epsilon$', x: [epsilon], y: [gap], colour: t.fg, symbol: 'diamond', size: 10 }]),
        ],
        {
          figure: fig,
          x: { label: 'smoothing $\\epsilon$', limits: [0, 0.5] },
          y: { label: 'optimal logit gap $\\Delta^*$', limits: [0, Math.ceil(Math.max(...gaps))] },
        },
      ),
    [gaps, epsilon, gap, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Where the smoothed loss is smallest"
      caption={`Left: the cross-entropy of $K = ${k}$ classes as a function of the gap $\\Delta$ between the true class's logit and the others' (all equal). With one-hot targets (blue) the loss falls for ever as $\\Delta$ grows, so training pushes the logits apart without limit. With smoothed targets (orange) the loss has a minimum (diamond) at $\\Delta^* = \\log(1 + K(1 - \\epsilon)/\\epsilon)$, where the predicted probabilities equal the targets and the loss equals their entropy. Right: $\\Delta^*$ against $\\epsilon$ (orange), with the current $\\epsilon$ as a diamond; drag the line to change $\\epsilon$.`}
      controls={
        <>
          <NumberField
            label="classes $K$"
            value={k}
            onChange={(v) => set({ k: v })}
            min={2}
            max={1000}
            integer
            log
            ladder={[2, 3, 10, 100, 1000]}
          />
          <NumberField
            label="smoothing $\epsilon$"
            value={epsilon}
            onChange={(v) => set({ epsilon: v })}
            min={0.005}
            max={0.5}
            step={0.005}
            ladder={[0.01, 0.05, 0.1, 0.2]}
          />
        </>
      }
      readouts={[
        { label: 'target on the true class', value: formatNumber(onTrue) },
        { label: 'target on each other class', value: formatNumber(onOther) },
        { label: 'optimal gap $\\Delta^*$', value: formatNumber(gap) },
        { label: 'smallest loss (nats)', value: formatNumber(floor) },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={720 / 480} build={buildLoss} />
        <ResponsiveChart
          className="min-w-0"
          aspect={720 / 480}
          build={buildGap}
          overlay={
            <DraggableLine
              axis="x"
              value={epsilon}
              onChange={(v) => set({ epsilon: Math.min(0.5, Math.max(0.005, Math.round(v * 200) / 200)) })}
              min={0.005}
              max={0.5}
              step={0.005}
              label="$\epsilon$"
              colour={t.tab2}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
