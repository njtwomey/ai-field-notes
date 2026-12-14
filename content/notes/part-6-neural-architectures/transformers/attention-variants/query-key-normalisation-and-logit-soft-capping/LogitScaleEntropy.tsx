import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { draw, entropyCurve, KEYS, type LogitVariant, sortedWeights, WIDTH } from '../_shared/logit-scale'

// The x axis is log10 of the weight scale σ, from 0.1 to 20.
const LOG_S = Array.from({ length: 47 }, (_, i) => -1 + i * 0.05)
const SIGMAS = LOG_S.map((l) => 10 ** l)
const RANKS = Array.from({ length: KEYS }, (_, i) => i + 1)
const MAX_ENTROPY = Math.log(KEYS)
const X_AXIS = {
  label: 'weight scale $\\sigma$ (log scale); logits grow as $\\sigma^2$',
  limits: [-1, 1.3] as [number, number],
  ticks: { interval: 1 },
  format: (v: number) => formatNumber(10 ** v),
}

/** Attention entropy against the scale of the logits, plain, soft-capped and QK-normalised. */
export function LogitScaleEntropy() {
  const t = useTokens()
  const { values, set } = useParams({ logSigma: 0.5, cap: 20, gain: 1, seed: 0 })
  const sigma = 10 ** values.logSigma
  const cap = Math.max(0.1, values.cap)
  const gain = Math.max(0.01, values.gain)
  const qk = useMemo(() => draw(values.seed), [values.seed])
  const variants: { key: LogitVariant; name: string; colour: string }[] = useMemo(
    () => [
      { key: 'plain', name: 'plain softmax', colour: t.tab3 },
      { key: 'capped', name: `soft-capped at $c$ = ${formatNumber(cap)}`, colour: t.tab0 },
      { key: 'normed', name: `QK-normalised, gain $g$ = ${formatNumber(gain)}`, colour: t.tab2 },
    ],
    [cap, gain, t],
  )
  const curves = useMemo(
    () => variants.map((v) => entropyCurve(qk, SIGMAS, v.key, cap, gain)),
    [qk, variants, cap, gain],
  )
  const sorted = useMemo(
    () => variants.map((v) => sortedWeights(qk, sigma, v.key, cap, gain)),
    [qk, variants, sigma, cap, gain],
  )
  const at = useMemo(
    () => variants.map((v) => entropyCurve(qk, [sigma], v.key, cap, gain)[0] ?? Number.NaN),
    [qk, variants, sigma, cap, gain],
  )

  const buildEntropy = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: `uniform over ${KEYS} keys: $\\log ${KEYS}$`,
              x: LOG_S,
              y: LOG_S.map(() => MAX_ENTROPY),
              colour: t.muted,
              dash: 'dashed',
            },
            ...variants.map((v, i) => ({ name: v.name, x: LOG_S, y: curves[i] ?? [], colour: v.colour, width: 2 })),
          ]),
          points([
            {
              name: 'at $\\sigma$',
              x: variants.map(() => values.logSigma),
              y: at,
              colour: t.fg,
              symbol: 'diamond',
              size: 9,
            },
          ]),
        ],
        {
          figure: fig,
          title: 'mean attention entropy',
          x: X_AXIS,
          y: { label: 'entropy (nats)', limits: [0, 4.5] },
        },
      ),
    [variants, curves, at, values.logSigma, t],
  )

  const buildWeights = useCallback(
    (fig: Figure) =>
      cartesian(
        [lines(variants.map((v, i) => ({ name: v.name, x: RANKS, y: sorted[i] ?? [], colour: v.colour, width: 2 })))],
        {
          figure: fig,
          title: `one query's weights at $\\sigma$ = ${formatNumber(sigma, { digits: 3 })}`,
          legend: false,
          x: { label: 'key, by rank of its weight', limits: [1, 24] },
          y: { label: 'attention weight', limits: [0, 1] },
        },
      ),
    [variants, sorted, sigma],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Logit scale against attention entropy"
      purpose="Drag the weight scale to see plain attention collapse onto one key as the logits grow, soft-capping stop the collapse, and QK normalisation remove the dependence on scale."
      caption={`Sixty-four random queries and keys of width ${WIDTH}, all multiplied by $\\sigma$, as when the query and key weights grow during training, so every logit grows as $\\sigma^2$. Left: the mean entropy of the attention rows; $\\log ${KEYS}$ = ${formatNumber(MAX_ENTROPY, { digits: 3 })} nats is uniform attention and 0 is one-hot. Plain softmax collapses towards one-hot as $\\sigma$ grows. Soft-capping replaces each logit $s$ by $c \\tanh(s/c)$; it follows plain softmax while the logits are small against $c$, then turns back up: every large logit is squashed towards $c$, so the top keys tie and share the weight. QK normalisation divides each query and key by its root mean square, so $\\sigma$ cancels and the entropy is set by the gain $g$ alone. Right: one query's weights in decreasing order at the chosen $\\sigma$. Drag the vertical line to change $\\sigma$.`}
      controls={
        <>
          <NumberField
            label="weight scale $\sigma$"
            value={Number(sigma.toFixed(3))}
            onChange={(v) => set({ logSigma: Math.log10(Math.min(20, Math.max(0.1, v))) })}
            min={0.1}
            max={20}
            log
            ladder={[0.3, 1, 3, 10]}
          />
          <NumberField
            label="soft cap $c$"
            value={values.cap}
            onChange={(v) => set({ cap: v })}
            min={0.5}
            max={100}
            step={0.5}
            ladder={[5, 20, 50]}
          />
          <NumberField
            label="QK-norm gain $g$"
            value={values.gain}
            onChange={(v) => set({ gain: v })}
            min={0.1}
            max={5}
            step={0.1}
            ladder={[0.5, 1, 2]}
          />
          <NumberField
            label="seed"
            value={values.seed}
            onChange={(v) => set({ seed: Math.max(0, Math.round(v)) })}
            min={0}
            max={999}
            step={1}
            integer
          />
        </>
      }
      readouts={variants.map((v, i) => ({
        label: `entropy, ${v.key === 'plain' ? 'plain' : v.key === 'capped' ? 'soft-capped' : 'QK-normalised'}`,
        value: `${formatNumber(at[i] ?? Number.NaN, { digits: 3 })} nats`,
      }))}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          aspect={1.2}
          build={buildEntropy}
          overlay={
            <DraggableLine
              colour={t.tab1}
              axis="x"
              value={values.logSigma}
              onChange={(v) => set({ logSigma: Math.min(1.3, Math.max(-1, v)) })}
              min={-1}
              max={1.3}
              step={0.01}
              label="weight scale"
            />
          }
        />
        <ResponsiveChart className="min-w-0" aspect={1.2} build={buildWeights} />
      </div>
    </FigureFrame>
  )
}
