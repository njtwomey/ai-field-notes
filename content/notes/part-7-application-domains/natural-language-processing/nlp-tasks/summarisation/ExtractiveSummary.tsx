import { useCallback, useMemo } from 'react'
import { cartesian, histogram, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Choice } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { cn } from '@/lib/utils'
import {
  ARTICLE,
  mmrSelect,
  redundancy,
  REFERENCE,
  type Scorer,
  scoreSummary,
  sentenceGeometry,
} from '../_shared/extractive'

const SCORERS: { value: Scorer; label: string }[] = [
  { value: 'lead', label: 'position (lead)' },
  { value: 'centroid', label: 'centroid' },
  { value: 'textrank', label: 'TextRank' },
]

const GEOMETRY = sentenceGeometry(ARTICLE)
const IDX = ARTICLE.map((_, i) => i + 1)
const HALF = 0.17
// Bar centres: relevance left of each sentence index, redundancy right of it.
const LEFT = IDX.map((x) => x - HALF)
const RIGHT = IDX.map((x) => x + HALF)

/** Extractive summarisation of an 8-sentence article: relevance scores, MMR selection and ROUGE against a reference. */
export function ExtractiveSummary() {
  const t = useTokens()
  const { values, set } = useParams({ scorer: 'centroid' as Scorer, k: 2, lambda: 1 })

  const m = useMemo(() => {
    const relevance = GEOMETRY.relevance[values.scorer]
    const { order } = mmrSelect(relevance, GEOMETRY.similarity, values.k, values.lambda)
    const inDocumentOrder = [...order].sort((a, b) => a - b)
    const summary = inDocumentOrder.map((i) => ARTICLE[i]).join(' ')
    return {
      relevance,
      order,
      redundant: redundancy(GEOMETRY.similarity, order),
      scores: scoreSummary(summary, REFERENCE),
    }
  }, [values.scorer, values.k, values.lambda])

  const build = useCallback(
    (fig: Figure) => {
      const picked = m.order.map((i) => i + 1)
      return cartesian(
        [
          histogram(LEFT, {
            bins: IDX.flatMap((x) => [x - 2 * HALF, x]),
            weights: m.relevance,
            name: 'relevance (scaled to max 1)',
            colour: t.tab0,
            opacity: 1,
          }),
          histogram(RIGHT, {
            bins: IDX.flatMap((x) => [x, x + 2 * HALF]),
            weights: m.redundant,
            name: 'largest similarity to the other picks',
            colour: t.tab1,
            opacity: 1,
          }),
          ...(picked.length > 0
            ? [
                points([
                  {
                    name: 'selected',
                    x: picked,
                    y: picked.map(() => 1.08),
                    colour: t.fg,
                    symbol: 'diamond',
                    size: 9,
                  },
                ]),
              ]
            : []),
        ],
        {
          figure: fig,
          x: { label: 'sentence', limits: [0.5, ARTICLE.length + 0.5], ticks: { interval: 1 } },
          y: { label: 'score', limits: [0, 1.15] },
        },
      )
    },
    [m, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Extractive summarisation with maximal marginal relevance"
      caption="Each sentence of the article gets a relevance score: its position, the cosine similarity of its TF-IDF vector to the article's mean vector (centroid), or its PageRank in the graph of sentence similarities (TextRank). MMR then picks $k$ sentences one at a time, each maximising $\lambda \times \text{relevance} - (1 - \lambda) \times$ its largest similarity to a sentence already picked. The first bar of each sentence is its relevance, the second its largest similarity to the other picks, and diamonds mark the picks. At $\lambda = 1$ the centroid scorer picks sentences 1 and 8, which say the same thing. Below about $\lambda = 0.62$ it replaces sentence 8 with one that adds content (sentence 3 from $\lambda = 0.61$), and below about $\lambda = 0.47$ with sentence 7, a side detail. ROUGE compares the picks, in article order, with the reference summary."
      controls={
        <>
          <Choice
            label="relevance"
            value={values.scorer}
            options={SCORERS}
            onChange={(v) => set({ scorer: v })}
            width="auto"
          />
          <NumberField
            label="sentences $k$"
            value={values.k}
            onChange={(v) => set({ k: v })}
            min={1}
            max={4}
            step={1}
            integer
            ladder={[1, 2, 3, 4]}
          />
          <NumberField
            label="relevance weight $\lambda$"
            value={values.lambda}
            onChange={(v) => set({ lambda: v })}
            min={0}
            max={1}
            step={0.01}
            ladder={[0, 0.3, 0.5, 0.7, 1]}
          />
        </>
      }
      readouts={[
        { label: 'picked, in order', value: m.order.map((i) => i + 1).join(', ') },
        {
          label: 'ROUGE-1 recall / F1',
          value: `${formatNumber(m.scores.rouge1.recall)} / ${formatNumber(m.scores.rouge1.f1)}`,
        },
        {
          label: 'ROUGE-2 recall / F1',
          value: `${formatNumber(m.scores.rouge2.recall)} / ${formatNumber(m.scores.rouge2.f1)}`,
        },
        { label: 'ROUGE-L F1', value: formatNumber(m.scores.rougeL) },
        { label: 'words', value: String(m.scores.words) },
      ]}
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.4} build={build} />
      <ol className="h-56 space-y-1 overflow-auto rounded-lg border p-2 text-sm">
        {ARTICLE.map((s, i) => {
          const rank = m.order.indexOf(i)
          return (
            <li
              key={i}
              className={cn(
                'flex gap-2 rounded px-1.5 py-0.5',
                rank >= 0 ? 'bg-muted text-foreground' : 'text-muted-foreground',
              )}
            >
              <span className="w-5 shrink-0 text-right font-mono tabular-nums">{i + 1}</span>
              <span className="flex-1">{s}</span>
              <span className="w-14 shrink-0 text-right font-mono text-xs tabular-nums">
                {rank >= 0 ? `pick ${rank + 1}` : ''}
              </span>
            </li>
          )
        })}
      </ol>
      <p className="text-sm text-muted-foreground">
        <span className="font-medium text-foreground">Reference:</span> {REFERENCE}
      </p>
    </FigureFrame>
  )
}
