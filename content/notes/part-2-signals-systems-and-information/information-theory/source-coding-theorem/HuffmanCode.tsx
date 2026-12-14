import { useCallback, useMemo } from 'react'
import { cartesian, histogram, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { entropy, expectedLength, huffman, kraftSum, shannonCode } from 'omai-engine/information'
import { item } from 'omai-engine/tensor'

const PRESETS = {
  dyadic: [0.5, 0.25, 0.125, 0.125],
  textbook: [0.4, 0.2, 0.2, 0.1, 0.1],
  skewed: [0.7, 0.1, 0.1, 0.05, 0.05],
  uniform: [0.2, 0.2, 0.2, 0.2, 0.2],
} as const
type Preset = keyof typeof PRESETS
const SYMBOLS = ['a', 'b', 'c', 'd', 'e']

const PRESET_OPTIONS: { value: Preset; label: string }[] = [
  { value: 'dyadic', label: '½, ¼, ⅛, ⅛' },
  { value: 'textbook', label: '0.4, 0.2, 0.2, 0.1, 0.1' },
  { value: 'skewed', label: '0.7, 0.1, 0.1, 0.05, 0.05' },
  { value: 'uniform', label: 'uniform over 5' },
]

/** Code lengths from Huffman's algorithm against the ideal −log₂ p and the Shannon lengths ⌈−log₂ p⌉. */
export function HuffmanCode() {
  const { values, set } = useParams({ preset: 'textbook' as Preset })
  const tokens = useTokens()
  const probs = PRESETS[values.preset]

  const r = useMemo(() => {
    // Huffman's code (ties broken by creation order; 0 for the first child, 1 for the second) and Shannon's code.
    const huffmanCode = huffman(probs)
    const huff = huffmanCode.codewords.map((w) => w.length)
    const shannon = shannonCode(probs).codewords.map((w) => w.length)
    return {
      codes: huffmanCode.codewords.map((w) => w.join('')),
      ideal: probs.map((p) => -Math.log2(p)),
      shannon,
      huff,
      entropy: item(entropy(probs, { base: 2 })),
      huffLength: expectedLength(huff, probs),
      shannonLength: expectedLength(shannon, probs),
      kraft: kraftSum(huff),
    }
  }, [probs])

  const build = useCallback(
    (fig: Figure) => {
      const index = probs.map((_, i) => i + 1)
      return cartesian(
        [
          histogram(index, {
            bins: index.flatMap((i) => [i - 0.4, i + 0.4]),
            weights: r.huff,
            name: 'Huffman length',
            colour: tokens.tab0,
            opacity: 1,
          }),
          points([
            { name: 'Shannon length ⌈−log₂ p⌉', x: index, y: r.shannon, colour: tokens.tab1, size: 10 },
            { name: 'ideal −log₂ p', x: index, y: r.ideal, colour: tokens.fg, symbol: 'diamond', size: 12 },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'symbol (a, b, c, …)', limits: [0.5, 5.5], ticks: { interval: 1 } },
          y: { label: 'bits', limits: [0, 5] },
        },
      )
    },
    [probs, r, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Huffman coding"
      caption="Each symbol gets a binary codeword; no codeword is a prefix of another, so a stream of codewords decodes without separators. Bars: Huffman's code lengths. Ink diamonds: the ideal lengths $-\log_2 p$, which only an entropy-achieving code would use. Circles: Shannon's rounded-up lengths $\lceil -\log_2 p \rceil$. For the dyadic distribution every probability is a power of 1/2 and Huffman meets the entropy exactly."
      controls={
        <Select
          width="auto"
          label="distribution"
          value={values.preset}
          options={PRESET_OPTIONS}
          onChange={(v) => set({ preset: v })}
        />
      }
      readouts={[
        { label: 'code', value: r.codes.map((c, i) => `${SYMBOLS[i]}:${c}`).join('  ') },
        { label: 'entropy H', value: `${formatNumber(r.entropy)} bits` },
        { label: 'Huffman E[L]', value: `${formatNumber(r.huffLength)} bits` },
        { label: 'Shannon E[L]', value: `${formatNumber(r.shannonLength)} bits` },
        { label: 'Kraft sum Σ 2^−ℓ', value: formatNumber(r.kraft) },
      ]}
    >
      <ResponsiveChart aspect={2.4} narrowAspect={1.5} build={build} />
    </FigureFrame>
  )
}
