import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  Select,
} from 'omai-render/react'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item as tensorItem } from 'omai-engine/tensor'

const SENTENCES = {
  sentiment: {
    label: 'sentiment review',
    text: 'The documentary delivers an extraordinary narrative with compelling interviews and stunning cinematography.',
    synonyms: {
      extraordinary: 'remarkable',
      narrative: 'story',
      compelling: 'fascinating',
      stunning: 'breathtaking',
      interviews: 'discussions',
      cinematography: 'visuals',
    },
    backTrans:
      'The documentary provides a remarkable story featuring fascinating discussions and breathtaking visuals.',
  },
  news: {
    label: 'economic report',
    text: 'Central banks lowered target interest rates to stimulate business investment and reduce unemployment.',
    synonyms: {
      lowered: 'reduced',
      target: 'benchmark',
      stimulate: 'encourage',
      investment: 'spending',
      reduce: 'lower',
      unemployment: 'joblessness',
    },
    backTrans: 'Central banks reduced benchmark rates to encourage business spending and decrease joblessness.',
  },
  technical: {
    label: 'machine learning statement',
    text: 'Residual connections facilitate gradient propagation across exceptionally deep feedforward neural architectures.',
    synonyms: {
      facilitate: 'enable',
      propagation: 'flow',
      exceptionally: 'remarkably',
      deep: 'layered',
      architectures: 'networks',
    },
    backTrans: 'Skip connections enable gradient flow across remarkably deep feedforward network architectures.',
  },
} as const

type SentenceKey = keyof typeof SENTENCES
type Technique = 'synonym' | 'swap' | 'deletion' | 'backtrans'

const SENTENCE_OPTIONS: { value: SentenceKey; label: string }[] = [
  { value: 'sentiment', label: 'film review' },
  { value: 'news', label: 'economic report' },
  { value: 'technical', label: 'technical ML statement' },
]
const TECHNIQUES: { value: Technique; label: string }[] = [
  { value: 'synonym', label: 'EDA: synonym replacement' },
  { value: 'swap', label: 'EDA: random word swap' },
  { value: 'deletion', label: 'EDA: random word deletion' },
  { value: 'backtrans', label: 'back-translation (pivot)' },
]

export function TextAugmentationExplorer() {
  const tk = useTokens()
  const { values, set } = useParams({
    sentenceKey: 'sentiment' as SentenceKey,
    technique: 'synonym' as Technique,
    alpha: 0.15,
    seed: 1,
  })
  const { sentenceKey, technique, alpha, seed } = values
  const item = SENTENCES[sentenceKey]

  const transformed = useMemo(() => {
    const words = item.text.split(' ')
    if (technique === 'backtrans') {
      return item.backTrans
    }
    if (technique === 'synonym') {
      const synMap = item.synonyms as Record<string, string>
      return words
        .map((w, i) => {
          const clean = w.toLowerCase().replace(/[^\w]/g, '')
          if (
            synMap[clean] &&
            tensorItem(new Generator(keyFromPath(0, seed, 'synonym', i)).uniform([])) < alpha * 2.5
          ) {
            return synMap[clean]
          }
          return w
        })
        .join(' ')
    }
    if (technique === 'swap') {
      const copy = [...words]
      const swaps = Math.max(1, Math.round(alpha * copy.length))
      for (let s = 0; s < swaps; s++) {
        const i = (s * 3) % copy.length
        const j = (s * 3 + 1) % copy.length
        const tmp = copy[i]
        copy[i] = copy[j]
        copy[j] = tmp
      }
      return copy.join(' ')
    }
    // Deletion
    return words.filter((_, idx) => idx % Math.round(1 / alpha) !== 0).join(' ')
  }, [item, technique, alpha, seed])

  // Curves across alpha from 0.05 to 0.4
  const tradeOff = useMemo(() => {
    const alphas = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4]
    // Semantic fidelity drops with alpha: 1 - 0.9 * alpha
    const fidelity = alphas.map((a) => Math.max(0.4, 1 - 1.2 * a))
    // Lexical novelty rises with alpha: 0.2 + 1.8 * a
    const novelty = alphas.map((a) => Math.min(1.0, 0.15 + 1.9 * a))
    return { alphas, fidelity, novelty }
  }, [])

  const currentFidelity = Math.max(0.4, 1 - 1.2 * alpha)
  const currentNovelty = Math.min(1.0, 0.15 + 1.9 * alpha)

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'semantic fidelity', x: tradeOff.alphas, y: tradeOff.fidelity, colour: tk.tab0 },
            { name: 'lexical novelty', x: tradeOff.alphas, y: tradeOff.novelty, colour: tk.tab1 },
            {
              name: 'recommended $\\alpha = 0.15$',
              x: [0.15, 0.15],
              y: [0, 1.05],
              colour: tk.muted,
              width: 1,
              opacity: 0.7,
              dash: 'dashed',
            },
          ]),
        ],
        {
          figure: fig,
          title: 'fidelity and diversity across mutation rate',
          x: { label: 'mutation strength $\\alpha$', limits: [0.05, 0.4] },
          y: { label: 'index score', limits: [0, 1.05] },
        },
      ),
    [tradeOff, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Text augmentation trade-off: lexical novelty vs semantic preservation"
      caption="Trade-off between lexical diversity (novelty) and semantic label preservation (fidelity) as mutation rate $\alpha$ varies. Small perturbation ($\alpha \approx 0.1$ to $0.15$) generates diverse linguistic variants without corrupting class labels. Excessive mutation rates ($\alpha > 0.3$) disrupt grammatical syntax and invert semantic polarity. Drag the mutation handle to adjust the transformation strength."
      controls={
        <>
          <Select
            label="source text"
            value={sentenceKey}
            options={SENTENCE_OPTIONS}
            onChange={(v) => set({ sentenceKey: v })}
          />
          <Select
            label="augmentation method"
            value={technique}
            options={TECHNIQUES}
            onChange={(v) => set({ technique: v })}
          />
          <NumberField
            label="mutation strength $\alpha$"
            value={alpha}
            onChange={(v) => set({ alpha: v })}
            min={0.05}
            max={0.4}
            step={0.05}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} integer slider={false} />
        </>
      }
      readouts={[
        { label: 'mutation strength $\\alpha$', value: alpha.toFixed(2) },
        { label: 'semantic fidelity', value: `${(currentFidelity * 100).toFixed(0)}%` },
        { label: 'lexical novelty', value: `${(currentNovelty * 100).toFixed(0)}%` },
        { label: 'augmented preview', value: transformed.slice(0, 28) + '...' },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 280}
        narrowAspect={1.4}
        build={build}
        overlay={
          <DraggableLine
            colour={tk.tab2}
            axis="x"
            value={alpha}
            onChange={(val) => set({ alpha: Math.max(0.05, Math.min(0.4, Math.round(val * 20) / 20)) })}
            min={0.05}
            max={0.4}
            step={0.05}
            label={`$\\alpha = ${alpha.toFixed(2)}$`}
          />
        }
      />
    </FigureFrame>
  )
}
