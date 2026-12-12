import { useCallback, useMemo } from 'react'
import { cartesian, histogram } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { entropy } from 'omai-engine/information'
import { composeProcessors, temperatureProcessor, topKProcessor, topPProcessor } from 'omai-engine/nn'
import { Generator } from 'omai-engine/random'
import { item, softmax, toFlat } from 'omai-engine/tensor'
import { barBins, useHeldRange } from '../../../_shared/axis-helpers'

const V = 30
const RANKS = Array.from({ length: V }, (_, i) => i + 1)

/** Fixed next-token logits with a long tail: a Zipf-like decay plus a little seeded noise, sorted by size. */
const LOGITS = (() => {
  const r = new Generator(7)
  return RANKS.map((i) => 3 - 1.2 * Math.log(i) + 0.3 * item(r.normal([]))).sort((a, b) => b - a)
})()

const entropyBits = (p: number[]) => item(entropy(p, { base: 2 }))

/** Temperature, then top-k, then top-p, applied to one next-token distribution. */
export function NextTokenSampler() {
  const tk = useTokens()
  const { values: state, set } = useParams({ logT: 0, k: V, topP: 1 })
  const t = 10 ** state.logT

  const r = useMemo(() => {
    const scaled = temperatureProcessor(t)(LOGITS, [])
    const tempered = [...toFlat(softmax(scaled))]
    // Temperature, then the nucleus of the tempered distribution, then the k most probable of what is left.
    const processed = composeProcessors(topPProcessor(state.topP), topKProcessor(state.k))(scaled, [])
    const kept = processed.filter(Number.isFinite).length
    const mass = tempered.reduce((a, q, i) => (Number.isFinite(processed[i]) ? a + q : a), 0)
    const final = [...toFlat(softmax(processed))]
    return { tempered, final, kept, mass }
  }, [t, state.k, state.topP])

  // The probability axis starts at 0 and only grows, so a drag does not rescale it.
  const yRange = useHeldRange([0, Math.max(...r.tempered, ...r.final) * 1.05])
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          histogram(RANKS, {
            ...barBins(RANKS, r.tempered, 0.4),
            name: 'after temperature',
            colour: tk.muted,
            opacity: 1,
          }),
          histogram(RANKS, {
            ...barBins(RANKS, r.final, 0.4),
            name: 'sampling distribution',
            colour: tk.tab0,
            opacity: 0.85,
          }),
        ],
        {
          figure: fig,
          x: { label: 'token rank', limits: [0.5, 30.5] },
          y: { label: 'probability', limits: yRange },
        },
      ),
    [r, yRange, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Temperature, top-k and top-p on one distribution"
      controls={
        <>
          <NumberField
            label="temperature T"
            value={t}
            onChange={(v) => set({ logT: Math.log10(v) })}
            min={0.1}
            max={10 ** 0.5}
            log
            slider={false}
          />
          <NumberField
            label="top-k"
            value={state.k}
            onChange={(k) => set({ k })}
            min={1}
            max={V}
            integer
            slider={false}
          />
          <NumberField
            label="top-p"
            value={state.topP}
            onChange={(topP) => set({ topP })}
            min={0.05}
            max={1}
            step={0.01}
            slider={false}
          />
        </>
      }
      caption="Thirty candidate next tokens, ordered by the model's logit. Grey bars are the softmax at temperature T. Top-k keeps the k most probable tokens and top-p keeps the smallest set whose probability reaches p; the coloured bars are what remains after both, renormalised to sum to one. Low temperature concentrates mass on the first token; high temperature flattens the tail, and the truncations cut it off again."

      readouts={[
        { label: 'tokens kept', value: String(r.kept) },
        { label: 'mass kept before renormalising', value: formatNumber(r.mass) },
        { label: 'entropy after temperature (bits)', value: formatNumber(entropyBits(r.tempered)) },
        { label: 'entropy of sampling distribution (bits)', value: formatNumber(entropyBits(r.final)) },
      ]}
    >
      <ResponsiveChart aspect={720 / 300} narrowAspect={1.3} build={build} />
    </FigureFrame>
  )
}
