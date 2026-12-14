import { useCallback, useMemo } from 'react'
import { cartesian, histogram, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { entropy } from 'omai-engine/information'
import { item, softmax as softmaxTensor, toFlat } from 'omai-engine/tensor'
import { MathText } from '@/components/content/MathText'

const WORDS = ['goal', 'match', 'team', 'league', 'club', 'transfer', 'fee', 'deal', 'market', 'shares', 'bank', 'rate']
const X = WORDS.map((_, i) => i + 1)
const Y_RANGE: [number, number] = [0, 0.6]
const BINS = X.flatMap((k) => [k - 0.4, k + 0.4])

/** A topic as a bump of log-probability over the word axis: log β ∝ −(i − centre)² / (2 width²). */
function logTopic(centre: number, width: number): number[] {
  return X.map((i) => -((i - centre) ** 2) / (2 * width * width))
}

const softmax = (logits: number[]): number[] => toFlat(softmaxTensor(logits))

const perplexity = (p: number[]) => 2 ** item(entropy(p, { base: 2 }))

/** A mixture of two topics against their weighted product, over a twelve-word vocabulary. */
export function MixtureVsProduct() {
  const t = useTokens()
  const { values, set } = useParams({ theta: 0.5, width: 1.6 })
  const { theta, width } = values

  const { sport, finance, mixture, product } = useMemo(() => {
    const lA = logTopic(3, width)
    const lB = logTopic(9, width)
    const sport = softmax(lA)
    const finance = softmax(lB)
    // LDA: average the probabilities. ProdLDA with B = log β: average the logits, then renormalise.
    const mixture = sport.map((p, i) => theta * p + (1 - theta) * finance[i])
    const product = softmax(lA.map((l, i) => theta * l + (1 - theta) * lB[i]))
    return { sport, finance, mixture, product }
  }, [theta, width])

  const top = (p: number[]) => WORDS[p.indexOf(Math.max(...p))]

  const panel = useCallback(
    (name: string, p: number[], colour: string) => (fig: Figure) =>
      cartesian(
        [
          histogram(X, { bins: BINS, weights: p, name, colour, opacity: 1 }),
          lines([
            { name: 'topic 1 (sport)', x: X, y: sport, colour: t.tab0, dash: 'dashed' },
            { name: 'topic 2 (finance)', x: X, y: finance, colour: t.tab1, dash: 'dashed' },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'word', limits: [0.5, X.length + 0.5], ticks: { interval: 1 } },
          y: { label: '$p(w \\mid \\theta)$', limits: Y_RANGE },
        },
      ),
    [t, sport, finance],
  )
  const buildMixture = useMemo(() => panel('mixture', mixture, t.tab2), [panel, mixture, t])
  const buildProduct = useMemo(() => panel('product', product, t.tab3), [panel, product, t])

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Mixture against product of experts"
      controls={
        <>
          <NumberField
            label="$\theta_1$ (weight of topic 1)"
            value={theta}
            onChange={(v) => set({ theta: v })}
            min={0}
            max={1}
            step={0.01}
          />
          <NumberField
            label="topic width"
            value={width}
            onChange={(v) => set({ width: v })}
            min={0.8}
            max={3}
            step={0.1}
          />
        </>
      }
      caption={
        <MathText
          text={`Two topics over twelve words: ${WORDS.map((w, i) => `${i + 1} ${w}`).join(', ')}. Left (green): LDA's word distribution $\\theta_1\\betavec_1 + \\theta_2\\betavec_2$ spreads over both topics' words. Right (yellow): ProdLDA's $\\operatorname{softmax}(\\theta_1\\log\\betavec_1 + \\theta_2\\log\\betavec_2)$ concentrates on the words both topics give some weight, here the football transfer market, and is about as narrow as a single topic. The dashed lines are the two topics (sport blue, finance orange).`}
        />
      }
      readouts={[
        { label: 'perplexity of one topic', value: formatNumber(perplexity(sport)) },
        { label: 'mixture', value: formatNumber(perplexity(mixture)) },
        { label: 'product', value: formatNumber(perplexity(product)) },
        { label: 'most probable word under the product', value: top(product) },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={720 / 260} narrowAspect={350 / 260} build={buildMixture} />
        <ResponsiveChart className="min-w-0" aspect={720 / 260} narrowAspect={350 / 260} build={buildProduct} />
      </div>
    </FigureFrame>
  )
}
