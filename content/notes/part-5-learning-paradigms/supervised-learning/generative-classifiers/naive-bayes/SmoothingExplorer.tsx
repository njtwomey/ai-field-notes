import { useCallback, useMemo } from 'react'
import { bars, cartesian } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { type EventModel, MESSAGES, textNaiveBayes } from '../_shared/naive-bayes-text'

type Message = (typeof MESSAGES)[number]

/** Each vocabulary word's evidence for spam in one message, under a chosen event model and smoothing. */
export function SmoothingExplorer() {
  const { values: s, set } = useParams({
    message: 'free lunch today' as Message,
    model: 'multinomial' as EventModel,
    alpha: 1,
  })
  const t = useTokens()
  const r = useMemo(() => textNaiveBayes(s.model, s.alpha, s.message), [s.model, s.alpha, s.message])
  const total = r.evidence.reduce((a, b) => a + b, 0)

  const build = useCallback(
    (fig: Figure) => {
      // Words in the message first, then the rest, each group in vocabulary order; top of the chart first.
      const order = r.vocabulary
        .map((_, j) => j)
        .sort((a, b) => Number(r.counts[b] > 0) - Number(r.counts[a] > 0) || a - b)
        .reverse()
      const label = (j: number) => (r.counts[j] > 0 ? `${r.vocabulary[j]} ×${r.counts[j]}` : r.vocabulary[j])
      return cartesian(
        [
          bars(
            order.map(label),
            [
              { name: 'towards spam', values: order.map((j) => Math.max(0, r.evidence[j])), colour: t.tab1 },
              { name: 'towards ham', values: order.map((j) => Math.min(0, r.evidence[j])), colour: t.tab0 },
            ],
            { horizontal: true, stacked: true },
          ),
        ],
        { figure: fig, x: { label: 'contribution to log-odds of spam' }, y: { label: '' } },
      )
    },
    [r, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Where a naive Bayes verdict comes from"
      caption="Naive Bayes trained on the eleven messages of the table above, with omai's multinomial or Bernoulli event model. Each bar is one vocabulary word's term in the log-odds of spam for the chosen message; words in the message are listed first with their counts. In the multinomial model only words present in the message contribute. In the Bernoulli model every absent word contributes too, through $\log(1 - \theta)$. Lower the smoothing $\alpha$ towards zero to see unseen words take over: a word never seen in one class drives that class's probability towards zero, whatever the other words say."
      controls={
        <>
          <Select
            label="message"
            value={s.message}
            onChange={(v) => set({ message: v as Message })}
            options={MESSAGES.map((m) => ({ value: m, label: m }))}
          />
          <Select
            label="event model"
            value={s.model}
            onChange={(v) => set({ model: v as EventModel })}
            options={[
              { value: 'multinomial', label: 'multinomial (counts)' },
              { value: 'bernoulli', label: 'Bernoulli (presence)' },
            ]}
          />
          <NumberField
            label="smoothing α"
            value={s.alpha}
            onChange={(v) => set({ alpha: v })}
            min={0.001}
            max={5}
            step={0.001}
            ladder={[0.001, 0.01, 0.1, 0.5, 1, 2]}
          />
        </>
      }
      readouts={[
        { label: 'log prior odds', value: formatNumber(r.logPriorOdds) },
        { label: 'sum of word terms', value: formatNumber(total) },
        { label: 'P(spam | message)', value: formatNumber(r.pSpam) },
      ]}
    >
      <ResponsiveChart aspect={720 / 520} build={build} />
    </FigureFrame>
  )
}
