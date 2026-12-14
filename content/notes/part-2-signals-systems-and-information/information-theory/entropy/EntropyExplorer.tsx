import { useCallback, useMemo } from 'react'
import { cartesian, histogram, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { binaryEntropy, entropy } from 'omai-engine/information'
import { item, linspace, softmax, toFlat } from 'omai-engine/tensor'

const P_GRID = toFlat(linspace(0.001, 0.999, 199))
const BERNOULLI_CURVE = toFlat(binaryEntropy(P_GRID, { base: 2 }))

/**
 * Left: the entropy of a coin as a function of P(heads), with the chosen p on the curve. Right: a categorical
 * distribution over $K$ outcomes whose logits fall linearly with index; sharpness 0 is uniform and entropy log K.
 */
export function EntropyExplorer() {
  const { values, set } = useParams({ p: 0.9, k: 6, sharpness: 0.6 })
  const tokens = useTokens()
  const setP = (v: number) => set({ p: v })

  const coin = item(binaryEntropy(values.p, { base: 2 }))

  const cat = useMemo(() => {
    const logits = Array.from({ length: values.k }, (_, i) => -values.sharpness * i)
    const probs = toFlat(softmax(logits))
    return { probs, h: item(entropy(probs, { base: 2 })) }
  }, [values.k, values.sharpness])

  // p is the horizontal position of a point on the curve, so dragging along the axis sets it.
  const buildCoin = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: '$H(p)$ in bits', x: P_GRID, y: BERNOULLI_CURVE, colour: tokens.tab0 }]),
          points([{ name: 'chosen $p$', x: [values.p], y: [coin], colour: tokens.fg }]),
        ],
        {
          figure: fig,
          x: { label: '$p = P$(heads)', limits: [0, 1] },
          y: { label: 'entropy (bits)', limits: [0, 1.05] },
        },
      ),
    [values.p, coin, tokens],
  )
  const buildCategorical = useCallback(
    (fig: Figure) => {
      const outcomes = cat.probs.map((_, i) => i + 1)
      return cartesian(
        [
          histogram(outcomes, {
            bins: outcomes.flatMap((o) => [o - 0.4, o + 0.4]),
            weights: cat.probs,
            name: '$P$(outcome)',
            colour: tokens.tab0,
            opacity: 1,
          }),
          lines([
            {
              name: 'uniform $1/K$',
              x: [0.5, values.k + 0.5],
              y: [1 / values.k, 1 / values.k],
              colour: tokens.tab1,
              dash: 'dashed',
            },
          ]),
        ],
        { figure: fig, x: { label: 'outcome', limits: [0.5, 12.5] }, y: { label: 'probability', limits: [0, 1] } },
      )
    },
    [cat, values.k, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Entropy of a coin and of a die with $K$ faces"
      caption="Left: the entropy of a coin that lands heads with probability $p$, in bits. It is 1 bit for a fair coin and falls to 0 as the outcome becomes certain. Drag the line or use the slider. Right: a distribution over $K$ outcomes whose probabilities fall geometrically with the outcome's index. At sharpness 0 it is uniform and its entropy reaches the maximum $\log_2 K$; sharper distributions are more predictable and have lower entropy."
      controls={
        <>
          <NumberField label="coin: P(heads) $p$" value={values.p} onChange={setP} min={0.01} max={0.99} step={0.01} />
          <NumberField label="outcomes $K$" value={values.k} onChange={(v) => set({ k: v })} min={2} max={12} integer />
          <NumberField
            label="sharpness"
            value={values.sharpness}
            onChange={(v) => set({ sharpness: v })}
            min={0}
            max={3}
            step={0.05}
          />
        </>
      }
      readouts={[
        { label: 'coin entropy', value: `${formatNumber(coin)} bits` },
        { label: '$K$-outcome entropy', value: `${formatNumber(cat.h)} bits` },
        { label: 'maximum $\\log_2 K$', value: `${formatNumber(Math.log2(values.k))} bits` },
        { label: 'effective outcomes $2^H$', value: formatNumber(2 ** cat.h) },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart
          aspect={1.2}
          narrowAspect={1.5}
          build={buildCoin}
          overlay={
            <DraggableLine
              colour={tokens.tab2}
              axis="x"
              value={values.p}
              onChange={setP}
              min={0.01}
              max={0.99}
              step={0.01}
              label="$p$"
            />
          }
        />
        <ResponsiveChart aspect={1.2} narrowAspect={1.5} build={buildCategorical} />
      </div>
    </FigureFrame>
  )
}
