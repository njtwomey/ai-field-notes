import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  NumberField,
  onGraph,
  ResponsiveChart,
  Select,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { brierScoreLoss, logLoss } from 'omai-engine/metrics'
import { useHeldRange } from '../../../../_shared/axis-helpers'

const P = Array.from({ length: 197 }, (_, i) => 0.01 + i * 0.005)

type Rule = 'log' | 'brier' | 'wrong'

/** The average penalty per message when k of 10 look-alike messages are billing and the model says billing with p. */
function penalty(rule: Rule, k: number, p: number): number {
  const a = k / 10
  // One billing message (label 1) with weight a and one other (label 0) with weight 1 − a, both told p.
  const weighted = { sampleWeight: [a, 1 - a] }
  if (rule === 'log')
    return logLoss(
      [1, 0],
      [
        [1 - p, p],
        [1 - p, p],
      ],
      { ...weighted, labels: [0, 1] },
    ).estimate.value
  if (rule === 'brier') return brierScoreLoss([1, 0], [p, p], weighted).estimate.value
  // Right or wrong only: the model's answer is drawn with these probabilities and only mistakes are counted.
  return a * (1 - p) + (1 - a) * p
}

const RULES: { value: Rule; label: string }[] = [
  { value: 'log', label: 'log loss (the usual training penalty)' },
  { value: 'brier', label: 'squared error (Brier)' },
  { value: 'wrong', label: 'right or wrong only' },
]

const snap = (v: number) => Number(Math.min(0.99, Math.max(0.01, Math.round(v * 100) / 100)).toFixed(2))

export function HonestPenalty() {
  const t = useTokens()
  const { values: state, set } = useParams({ k: 7, rule: 'log' as Rule, p: 0.5 })
  const { k, p, rule } = state
  const curve = useMemo(() => P.map((x) => penalty(rule, k, x)), [rule, k])
  const best = P[curve.indexOf(Math.min(...curve))]

  const lowest = Math.min(...curve)
  const now = penalty(rule, k, p)
  // The penalty axis starts at 0 and only grows while the rule stays the same.
  const yRange = useHeldRange([0, Math.max(...curve) * 1.05], rule)
  const f = useCallback((x: number) => penalty(rule, k, x), [rule, k])

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'penalty', x: P, y: curve, colour: t.tab0, width: 2 }]),
          points([{ name: 'lowest penalty', x: [best], y: [lowest], colour: t.fg, size: 9 }]),
        ],
        {
          figure: fig,
          x: { label: 'probability the model gives to "billing"', limits: [0, 1] },
          y: { label: 'average penalty per message', limits: yRange },
        },
      ),
    [curve, best, lowest, yRange, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Why the training penalty makes probabilities honest"
      controls={
        <>
          <NumberField
            label="billing messages, k of 10"
            value={k}
            onChange={(v) => set({ k: v })}
            min={0}
            max={10}
            integer
            slider={false}
          />
          <Select label="penalty" value={rule} options={RULES} onChange={(r) => set({ rule: r })} />
        </>
      }
      caption="Ten messages look the same to the model, and k of them really are billing. Whatever the model says for one, it says for all ten. Drag the marker to choose what it says. With log loss or squared error the penalty is lowest exactly at k/10: the honest answer wins, not certainty. With a right-or-wrong penalty the lowest point is always at 0 or 1, so a model trained that way learns to sound certain."
      readouts={[
        { label: 'model says', value: formatNumber(p) },
        { label: 'penalty', value: formatNumber(now) },
        { label: 'best thing to say', value: formatNumber(best) },
        { label: 'honest answer k/10', value: formatNumber(k / 10) },
      ]}
    >
      <div className="mx-auto w-full max-w-xl">
        <ResponsiveChart
          aspect={576 / 300}
          narrowAspect={1.3}
          build={build}
          overlay={
            <DraggablePoints
              points={[[p, now]]}
              constrain={onGraph(f, [0.01, 0.99])}
              colour={t.tab1}
              labels={['model says']}
              onChange={(pts) => {
                const q = pts[0]
                if (q) set({ p: snap(q[0]) })
              }}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
