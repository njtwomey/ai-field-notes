import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { linspace, toFlat } from 'omai-engine/tensor'
import { policyEntropy, softPolicy, softValue, temperatureFor } from '../_shared/soft-policy'

const ALPHAS = toFlat(linspace(-2, 2, 161)).map((e) => 10 ** e)
const LOG3 = Math.log(3)
const clampAlpha = (v: number) => Number(Math.min(100, Math.max(0.01, v)).toPrecision(3))

/**
 * The maximum-entropy policy of one state with three actions, π ∝ exp(Q/α), against the temperature α; and its entropy,
 * with the temperature that soft actor-critic's tuning settles on for a target entropy.
 */
export function SoftPolicyTemperature() {
  const t = useTokens()
  const { values, set } = useParams({ q1: 1, q2: 2, q3: 3, alpha: 1, target: 0.5 })
  const { q1, q2, q3, alpha, target } = values
  const q = useMemo(() => [q1, q2, q3], [q1, q2, q3])
  const colours = [t.tab0, t.tab1, t.tab2]

  const curves = useMemo(() => {
    const policies = ALPHAS.map((a) => softPolicy(q, a))
    return {
      probs: [0, 1, 2].map((k) => policies.map((p) => p[k])),
      entropy: policies.map(policyEntropy),
    }
  }, [q])
  const pi = softPolicy(q, alpha)
  const tuned = useMemo(() => temperatureFor(q, target), [q, target])

  const buildPolicy = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(curves.probs.map((y, k) => ({ name: `$\\pi(a_{${k + 1}})$`, x: ALPHAS, y, colour: colours[k] }))),
          points([{ name: 'at $\\alpha$', x: [alpha, alpha, alpha], y: pi, colour: t.fg, size: 8 }]),
        ],
        {
          figure: fig,
          x: { label: 'temperature $\\alpha$', scale: 'log', limits: [0.01, 100] },
          y: { label: 'probability', limits: [0, 1] },
        },
      ),
    [curves, alpha, pi, colours, t],
  )
  const buildEntropy = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'entropy $H(\\pi_\\alpha)$', x: ALPHAS, y: curves.entropy, colour: t.fg, width: 2 },
            { name: '$\\log 3$ (uniform)', x: [0.01, 100], y: [LOG3, LOG3], colour: t.muted, dash: 'dashed' },
          ]),
          points([
            {
              name: 'tuned $\\alpha$',
              x: [tuned],
              y: [policyEntropy(softPolicy(q, tuned))],
              colour: t.fg,
              symbol: 'diamond',
              size: 12,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'temperature $\\alpha$', scale: 'log', limits: [0.01, 100] },
          y: { label: 'entropy (nats)', limits: [0, 1.2] },
        },
      ),
    [curves, tuned, q, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The soft policy and its temperature"
      caption="One state with three actions whose values $Q$ are set below. Left: the maximum-entropy policy $\pi_\alpha(a) \propto \exp(Q(a)/\alpha)$ against the temperature $\alpha$ on a log scale; drag the vertical line to choose $\alpha$. A small $\alpha$ gives the greedy policy and a large $\alpha$ the uniform one. Right: the policy's entropy against $\alpha$, and the target entropy as a horizontal line you can drag. Soft actor-critic's temperature tuning raises $\alpha$ while the entropy is below the target and lowers it while above, so it settles where the curve meets the line (the diamond)."
      controls={
        <>
          <NumberField label="$Q(a_1)$" value={q1} onChange={(v) => set({ q1: v })} min={-3} max={5} step={0.1} />
          <NumberField label="$Q(a_2)$" value={q2} onChange={(v) => set({ q2: v })} min={-3} max={5} step={0.1} />
          <NumberField label="$Q(a_3)$" value={q3} onChange={(v) => set({ q3: v })} min={-3} max={5} step={0.1} />
          <NumberField
            label="temperature $\alpha$"
            value={alpha}
            onChange={(v) => set({ alpha: clampAlpha(v) })}
            min={0.01}
            max={100}
            log
            ladder={[0.01, 0.1, 0.5, 1, 2, 10, 100]}
          />
          <NumberField
            label="target entropy"
            value={target}
            onChange={(v) => set({ target: v })}
            min={0.01}
            max={1.09}
            step={0.01}
          />
        </>
      }
      readouts={[
        { label: '$\\pi_\\alpha$', value: pi.map((v) => formatNumber(v)).join(', ') },
        { label: 'soft value $\\alpha \\log \\sum \\exp(Q/\\alpha)$', value: formatNumber(softValue(q, alpha)) },
        {
          label: 'expected Q, entropy',
          value: `${formatNumber(pi.reduce((s, p, k) => s + p * q[k], 0))}, ${formatNumber(policyEntropy(pi))}`,
        },
        { label: 'tuned $\\alpha$ for the target', value: formatNumber(tuned) },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart
          aspect={1.1}
          build={buildPolicy}
          overlay={
            <DraggableLine
              colour={t.tab3}
              axis="x"
              value={alpha}
              onChange={(x) => set({ alpha: clampAlpha(x) })}
              min={0.01}
              max={100}
              label="$\alpha$"
            />
          }
        />
        <ResponsiveChart
          aspect={1.1}
          build={buildEntropy}
          overlay={
            <DraggableLine
              colour={t.tab3}
              axis="y"
              value={target}
              onChange={(y) => set({ target: Number(Math.min(1.09, Math.max(0.01, y)).toFixed(2)) })}
              min={0.01}
              max={1.09}
              step={0.01}
              label="target entropy"
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
