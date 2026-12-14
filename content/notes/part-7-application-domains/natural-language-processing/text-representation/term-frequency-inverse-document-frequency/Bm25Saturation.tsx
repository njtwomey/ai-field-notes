import { useCallback } from 'react'
import { cartesian, lines, type Curve } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'

const TF = Array.from({ length: 81 }, (_, i) => i / 4)
const LENGTHS = [
  { ratio: 0.5, name: 'half the average length' },
  { ratio: 1, name: 'average length' },
  { ratio: 2, name: 'twice the average length' },
]

/** BM25's term-frequency factor tf(k1 + 1) / (tf + k1(1 − b + b·L/avgL)) against tf, for three document lengths. */
export function Bm25Saturation() {
  const tk = useTokens()
  const { values, set } = useParams({ k1: 1.2, b: 0.75 })
  const { k1, b } = values

  const build = useCallback(
    (fig: Figure) => {
      const slots = [tk.tab0, tk.tab1, tk.tab2]
      const curves: Curve[] = [
        { name: 'raw tf', x: TF, y: TF, colour: tk.muted, width: 1, opacity: 0.7, dash: 'dashed' },
      ]
      LENGTHS.forEach(({ ratio, name }, slot) => {
        const K = k1 * (1 - b + b * ratio)
        curves.push({
          name,
          x: TF,
          y: TF.map((t) => (t === 0 ? 0 : (t * (k1 + 1)) / (t + K))),
          colour: slots[slot],
          width: 2,
        })
      })
      return cartesian([lines(curves)], {
        figure: fig,
        x: { label: 'term frequency tf', limits: [0, 20] },
        y: { label: 'tf factor', limits: [0, 4.2] },
      })
    },
    [k1, b, tk],
  )

  // At average length the normaliser 1 − b + b·1 is 1, so K = k1.
  const K = k1
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="BM25 saturates term frequency"
      caption="The weight BM25 gives to a term's frequency $\mathrm{tf}$ in a document, before multiplying by the term's IDF. Raw $\mathrm{tf}$ (dashed) grows without limit; the BM25 factor rises steeply for the first few occurrences and levels off at $k_1 + 1$. $k_1$ sets how quickly it saturates; $b$ sets how much a long document is penalised for its length. With $b = 0$ the three curves, for documents of half, once and twice the average length, coincide."
      controls={
        <>
          <NumberField
            label="saturation $k_1$"
            value={k1}
            onChange={(v) => set({ k1: v })}
            min={0}
            max={3}
            step={0.05}
          />
          <NumberField
            label="length normalisation $b$"
            value={b}
            onChange={(v) => set({ b: v })}
            min={0}
            max={1}
            step={0.05}
          />
        </>
      }
      readouts={[
        { label: 'asymptote $k_1 + 1$', value: formatNumber(k1 + 1) },
        { label: 'factor at tf = 1, average length', value: formatNumber((k1 + 1) / (1 + K)) },
        { label: 'factor at tf = 10, average length', value: formatNumber((10 * (k1 + 1)) / (10 + K)) },
      ]}
    >
      <ResponsiveChart aspect={720 / 300} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
