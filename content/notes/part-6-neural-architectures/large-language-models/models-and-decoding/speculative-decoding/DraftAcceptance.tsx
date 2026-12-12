import { useCallback, useMemo } from 'react'
import { cartesian, histogram, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Generator } from 'omai-engine/random'
import { totalVariation } from 'omai-engine/information'
import { item, softmax as softmaxOf, toFlat } from 'omai-engine/tensor'
import { barBins, useHeldRange } from '../../../_shared/axis-helpers'
import { expectedTokensPerCall, speculativeSpeedUp } from '../_shared/speculative-throughput'

const V = 12
const TOKENS = Array.from({ length: V }, (_, i) => i + 1)

// The target model's logits, and a fixed direction in which the draft model's logits err.
const { TARGET, NOISE } = (() => {
  const r = new Generator(11)
  const target = TOKENS.map((i) => 2 - 0.9 * Math.log(i) + 0.2 * item(r.normal([]))).sort((a, b) => b - a)
  return { TARGET: target, NOISE: TOKENS.map(() => item(r.normal([]))) }
})()

/** The softmax of logits divided by the temperature t. */
const softmax = (z: readonly number[], t = 1): number[] => [...toFlat(softmaxOf(z.map((v) => v / t)))]

/** Target p, draft q and the accepted mass min(p, q); the grey remainder of each p bar is the residual max(0, p − q). */
export function DraftAcceptance() {
  const tk = useTokens()
  const { values: state, set } = useParams({ error: 0.8, logTemp: 0, gamma: 4, cost: 0.05 })

  const r = useMemo(() => {
    const p = softmax(TARGET)
    const q = softmax(
      TARGET.map((z, i) => z + state.error * NOISE[i]),
      10 ** state.logTemp,
    )
    const accepted = p.map((pi, i) => Math.min(pi, q[i]))
    // The acceptance rate α = Σ min(p, q) is one minus the total variation distance.
    const tv = item(totalVariation(p, q))
    return { p, q, accepted, alpha: 1 - tv, tv }
  }, [state.error, state.logTemp])

  const g = state.gamma
  const a = r.alpha
  // Expected tokens per target call and speed-up when each draft token is accepted independently with probability α.
  const perCall = expectedTokensPerCall(a, g)
  const speedUp = speculativeSpeedUp(a, g, state.cost)

  // The probability axis starts at 0 and only grows, so a drag does not rescale it.
  const yRange = useHeldRange([0, Math.max(...r.p, ...r.q) * 1.05])
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          histogram(TOKENS, { ...barBins(TOKENS, r.p, 0.4), name: 'target p', colour: tk.muted, opacity: 1 }),
          histogram(TOKENS, {
            ...barBins(TOKENS, r.accepted, 0.4),
            name: 'accepted min(p, q)',
            colour: tk.tab0,
            opacity: 1,
          }),
          points([{ name: 'draft q', x: TOKENS, y: r.q, colour: tk.tab1, size: 8 }]),
        ],
        {
          figure: fig,
          x: { label: 'token', limits: [0.5, 12.5] },
          y: { label: 'probability', limits: yRange },
        },
      ),
    [r, yRange, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="How much of the draft survives"
      controls={
        <>
          <NumberField
            label="draft error"
            value={state.error}
            onChange={(error) => set({ error })}
            min={0}
            max={2.5}
            step={0.05}
            slider={false}
          />
          <NumberField
            label="draft temperature"
            value={10 ** state.logTemp}
            onChange={(v) => set({ logTemp: Math.log10(v) })}
            min={10 ** -0.5}
            max={10 ** 0.5}
            log
            slider={false}
          />
          <NumberField
            label="draft length γ"
            value={state.gamma}
            onChange={(gamma) => set({ gamma })}
            min={1}
            max={10}
            integer
            slider={false}
          />
          <NumberField
            label="draft cost c"
            value={state.cost}
            onChange={(cost) => set({ cost })}
            min={0}
            max={1}
            step={0.01}
            ladder={[0.02, 0.05, 0.2]}
            slider={false}
          />
        </>
      }
      caption="The target model's next-token distribution p (grey bars) and a draft model's q (points). A drafted token is kept with probability min(1, p/q), so the coloured part of each bar, min(p, q), is the probability that the step proposes and keeps that token. The grey remainder, max(0, p − q), is where the correction step resamples after a rejection. Together they rebuild p exactly. Draft error perturbs the draft's logits; draft temperature makes it over- or under-confident. Draft cost c is the price of one draft call as a fraction of a target call."
      readouts={[
        { label: 'acceptance rate α = Σ min(p, q)', value: formatNumber(a) },
        { label: 'total variation 1 − α', value: formatNumber(r.tv) },
        { label: 'expected tokens per target call', value: formatNumber(perCall) },
        { label: 'expected speed-up', value: formatNumber(speedUp) },
      ]}
    >
      <ResponsiveChart aspect={720 / 300} narrowAspect={1.3} build={build} />
    </FigureFrame>
  )
}
