import { useCallback, useMemo } from 'react'
import palette from '@design/palette.json'
import { cartesian, heatmap } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, ResponsiveChart, Toggle, useParams } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { causalMask, maskedSoftmax } from 'omai-engine/nn'
import { Generator } from 'omai-engine/random'
import { mul, softmax, toArray } from 'omai-engine/tensor'

const N = 8

// Fixed random attention scores [N, N], one row per query position.
const SCORES = mul(1.5, new Generator(3).normal([N, N]))

/** Softmax weights of each row, with the keys after the query left out when masked. */
const weights = (masked: boolean): number[][] =>
  toArray(masked ? maskedSoftmax(SCORES, causalMask(N)) : softmax(SCORES, -1)) as number[][]

const POS = Array.from({ length: N }, (_, i) => i)

/** Attention weights of an 8-token sequence with and without the causal mask. */
export function MaskedWeights() {
  const { values, set } = useParams({ masked: true as boolean })
  const w = useMemo(() => weights(values.masked), [values.masked])
  const future = w.reduce((a, row, i) => a + row.slice(i + 1).reduce((s, v) => s + v, 0), 0) / N

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [heatmap(w, { x: POS, y: POS, smooth: 'cells', ramp: palette.sequential, range: [0, 1], label: 'weight' })],
        {
          figure: fig,
          x: { label: 'key position $j$', limits: [-0.5, N - 0.5] },
          y: { label: 'query position $i$', limits: [-0.5, N - 0.5] },
        },
      ),
    [w],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Causal mask on attention weights"
      caption="Each row is one query position and holds its softmax weights over the key positions; every row sums to 1. With the mask on, scores for keys after the query are set to $-\infty$ before the softmax, so those weights are exactly 0 and the rest of the row is renormalised. Query 0 can attend only to itself."
      controls={<Toggle label="causal mask" value={values.masked} onChange={(v) => set({ masked: v })} />}
      readouts={[
        { label: 'mean weight on future keys', value: formatNumber(future) },
        { label: 'non-zero weights', value: `${w.flat().filter((v) => v > 0).length} of ${N * N}` },
      ]}
    >
      <ResponsiveChart aspect={720 / 340} narrowAspect={1.1} build={build} />
    </FigureFrame>
  )
}
