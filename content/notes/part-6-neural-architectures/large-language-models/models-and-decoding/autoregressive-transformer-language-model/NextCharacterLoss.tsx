import { useCallback, useMemo } from 'react'
import { cartesian, histogram, referenceLines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, Select, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { barBins } from '../../../_shared/axis-helpers'
import { nextCharacterLosses, showChar } from '../_shared/character-language-model'

const PHRASES = [
  { value: 'mary had a little lamb', label: 'mary had a little lamb (in the corpus)' },
  { value: 'humpty dumpty sat on a wall', label: 'humpty dumpty sat on a wall (in the corpus)' },
  { value: 'the cat sat on the mat', label: 'the cat sat on the mat (not in the corpus)' },
  { value: 'a little star sat on the hill', label: 'a little star sat on the hill (recombined words)' },
]

/** The loss at every position of a text from one scoring call of a character language model. */
export function NextCharacterLoss() {
  const t = useTokens()
  const { values, set } = useParams({ phrase: 'mary had a little lamb' as string, order: 3 })
  const { phrase, order } = values
  const result = useMemo(() => nextCharacterLosses(order, phrase), [order, phrase])
  const xs = useMemo(() => result.chars.map((_, i) => i), [result])
  const bits = useMemo(() => result.nats.map((v) => v / Math.LN2), [result])
  const mean = result.nats.reduce((a, b) => a + b, 0) / Math.max(1, result.nats.length)

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          histogram(xs, { ...barBins(xs, bits, 0.4), name: 'loss of each character', colour: t.tab0, opacity: 1 }),
          referenceLines({ y: [{ value: mean / Math.LN2, label: 'mean' }] }, { colour: t.fg, dash: 'dashed' }),
        ],
        {
          figure: fig,
          x: {
            label: 'predicted character',
            limits: [-0.5, xs.length - 0.5],
            ticks: { interval: 1 },
            format: (v: number) => (Number.isInteger(v) ? showChar(result.chars[v] ?? '') : ''),
          },
          y: { label: '−log₂ p(character | earlier ones), bits', limits: [0, Math.max(6, ...bits) * 1.05] },
        },
      ),
    [xs, bits, mean, result, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The training loss at every position"
      caption="A character n-gram language model of the nursery rhymes, standing in for a transformer, scores a phrase. One call returns the next-character distribution at every position, so the loss of all positions comes from a single pass, as it does for a causally masked transformer. Each bar is the loss of one character given the true characters before it (teacher forcing). The first character has no prediction. Order 1 ignores the context; higher orders see more of it, and the loss falls sharply inside words and phrases the model has seen, while the first letter of each word stays expensive."
      controls={
        <>
          <Select label="phrase" value={phrase} options={PHRASES} onChange={(v) => set({ phrase: v })} />
          <NumberField
            label="n-gram order"
            value={order}
            onChange={(v) => set({ order: v })}
            min={1}
            max={6}
            step={1}
            integer
            ladder={[1, 2, 3, 5]}
            slider={false}
          />
        </>
      }
      readouts={[
        { label: 'predictions from one call', value: String(result.nats.length) },
        { label: 'mean loss (nats per character)', value: formatNumber(mean) },
        { label: 'bits per character', value: formatNumber(mean / Math.LN2) },
        { label: 'perplexity', value: formatNumber(Math.exp(mean)) },
      ]}
    >
      <ResponsiveChart aspect={720 / 260} narrowAspect={1.2} build={build} />
    </FigureFrame>
  )
}
