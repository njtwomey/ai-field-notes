import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Choice } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { type BairdMethod, bairdRun } from '../_shared/baird'

const METHODS: { value: BairdMethod; label: string }[] = [
  { value: 'off-policy', label: 'off-policy semi-gradient TD' },
  { value: 'on-policy', label: 'on-policy semi-gradient TD' },
  { value: 'tdc', label: 'TDC (gradient TD)' },
]
const NAMES: Record<BairdMethod, string> = {
  'off-policy': 'off-policy TD',
  'on-policy': 'on-policy TD',
  tdc: 'TDC',
}

/** Baird's counterexample: the weights of one method, and the value error of all three, over the same steps. */
export function BairdDivergence() {
  const t = useTokens()
  const { values, set } = useParams({ method: 'off-policy' as BairdMethod, alpha: 0.01, steps: 1000, seed: 1 })
  const { method, alpha, steps, seed } = values

  const runs = useMemo(
    () => ({
      'off-policy': bairdRun('off-policy', alpha, steps, seed),
      'on-policy': bairdRun('on-policy', alpha, steps, seed),
      tdc: bairdRun('tdc', alpha, steps, seed),
    }),
    [alpha, steps, seed],
  )
  const shown = runs[method]
  const slot = useMemo(() => ({ 'off-policy': t.tab0, 'on-policy': t.tab1, tdc: t.tab2 }), [t])

  const buildWeights = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(
            shown.weights.map((w, j) => ({
              name: j < 6 ? `$w_${j + 1}$ (upper states)` : j === 6 ? '$w_7$ (lower state)' : '$w_8$ (shared)',
              x: shown.steps,
              y: w,
              colour: j < 6 ? t.tab0 : j === 6 ? t.tab1 : t.tab2,
              width: j < 6 ? 1 : 2,
            })),
          ),
        ],
        { figure: fig, x: { label: 'step', limits: [0, steps] }, y: { label: `weight (${NAMES[method]})` } },
      ),
    [shown, steps, method, t],
  )
  const buildError = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(
            METHODS.map(({ value }) => ({
              name: NAMES[value],
              x: runs[value].steps,
              // A log axis cannot show 0 or overflow; clamp both ends.
              y: runs[value].error.map((e) => (Number.isFinite(e) ? Math.min(Math.max(e, 1e-3), 1e30) : 1e30)),
              colour: slot[value],
              width: value === method ? 2.5 : 1.5,
            })),
          ),
        ],
        {
          figure: fig,
          x: { label: 'step', limits: [0, steps] },
          y: { label: '$\\sqrt{\\mathrm{VE}}$ (all true values are 0)', scale: 'log' },
        },
      ),
    [runs, steps, method, slot],
  )

  const last = (m: BairdMethod) => runs[m].error[runs[m].error.length - 1]
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Baird's counterexample"
      caption={`Seven states, every reward 0, discount 0.99, so every true value is 0. Each upper state $i$ has value $2w_i + w_8$ and the lower state $w_7 + 2w_8$, starting from $w = (1, 1, 1, 1, 1, 1, 10, 1)$. The behaviour policy moves to a random upper state with probability 6/7 and to the lower state with probability 1/7, so it visits the seven states equally often. The target policy always moves to the lower state. Top: the weights of the chosen method. Bottom: the root-mean-squared value error of all three methods on the same transitions, on a log scale. Off-policy semi-gradient TD diverges for every positive step size. The same learner on its own behaviour data (on-policy) converges towards 0. The gradient-TD method TDC (second step size 0.05) stays bounded off-policy: within a few hundred steps it reaches values that are almost equal across states, about 1.9, and then barely moves, because a constant value function $c$ has a Bellman error of only $(1 - \\gamma)c = 0.01c$, so the gradient towards 0 is tiny.`}
      controls={
        <>
          <Choice
            label="weights of"
            value={method}
            options={METHODS}
            onChange={(v) => set({ method: v })}
            width="auto"
          />
          <NumberField
            label="step size $\alpha$"
            value={alpha}
            onChange={(v) => set({ alpha: v })}
            min={0.001}
            max={0.05}
            step={0.001}
            ladder={[0.002, 0.005, 0.01, 0.02]}
          />
          <NumberField
            label="steps"
            value={steps}
            onChange={(v) => set({ steps: v })}
            min={100}
            max={20000}
            step={100}
            integer
            ladder={[500, 1000, 5000, 20000]}
          />
          <NumberField
            label="seed"
            value={seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={999}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: '$\\sqrt{\\mathrm{VE}}$ at the start', value: formatNumber(runs['off-policy'].error[0]) },
        { label: '$\\sqrt{\\mathrm{VE}}$, off-policy TD', value: formatNumber(last('off-policy')) },
        { label: '$\\sqrt{\\mathrm{VE}}$, on-policy TD', value: formatNumber(last('on-policy')) },
        { label: '$\\sqrt{\\mathrm{VE}}$, TDC', value: formatNumber(last('tdc')) },
      ]}
    >
      <ResponsiveChart aspect={720 / 260} narrowAspect={1.3} build={buildWeights} />
      <ResponsiveChart aspect={720 / 220} narrowAspect={1.4} build={buildError} />
    </FigureFrame>
  )
}
