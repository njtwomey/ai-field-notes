import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { associativeRecallByDimension } from '../../_shared/recall-probe'

const DIMS = [2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64]

/** MQAR accuracy of softmax attention, linear attention and the delta rule against the key dimension d. */
export function RecallByStateSize() {
  const t = useTokens()
  const { values: state, set } = useParams({ pairs: 16, beta: 1, d: 16 })
  const { pairs, beta } = state
  const r = useMemo(
    () => associativeRecallByDimension(5, { pairs, dims: DIMS, trials: 8, valueVocab: 32, scale: 30, beta }),
    [pairs, beta],
  )
  const i = DIMS.reduce((best, d, k) => (Math.abs(d - state.d) < Math.abs(DIMS[best] - state.d) ? k : best), 0)
  const d = DIMS[i]

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'softmax attention', x: DIMS, y: r.attention, colour: t.tab1, markers: true },
            { name: 'linear attention', x: DIMS, y: r.linear, colour: t.tab0, markers: true },
            { name: 'delta rule', x: DIMS, y: r.delta, colour: t.tab2, markers: true },
            { name: '$d = N$', x: [pairs, pairs], y: [0, 1.02], colour: t.muted, dash: 'dashed', width: 1 },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'key and value dimension $d$', scale: 'log', limits: [2, 64] },
          y: { label: 'MQAR accuracy', limits: [0, 1.02] },
        },
      ),
    [r, pairs, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Associative recall against state size"
      controls={
        <>
          <NumberField
            label="key-value pairs $N$"
            value={pairs}
            onChange={(v) => set({ pairs: v })}
            min={2}
            max={48}
            integer
            ladder={[8, 16, 32]}
          />
          <NumberField
            label="delta-rule strength $\beta$"
            value={beta}
            onChange={(v) => set({ beta: v })}
            min={0.01}
            max={1.99}
            ladder={[0.5, 1, 1.5]}
          />
        </>
      }
      caption="Multi-query associative recall with $N$ pairs, then every key as a query. Keys and values are random unit vectors in $d$ dimensions, the queries are the keys themselves, and a read counts as correct when its nearest value embedding (of 32) is the right one. Nothing is trained: each memory has ideal projections, so the curves show what the memory can hold. Softmax attention keeps all $N$ keys and values and finds the matching key once $d$ is large enough to tell $N$ random directions apart. Linear attention (an unnormalised sum of value-key outer products) and the delta rule keep a $d \times d$ state, and come close to full accuracy only once $d$ is about twice $N$, where their state of $d^2$ numbers is as large as the attention cache of $2Nd$ numbers. Drag the line to read the accuracies and memory sizes at one $d$. The delta rule with $\beta = 1$ stores each new pair exactly at the cost of the earlier ones, which with random keys that are never written twice does worse than adding; $\beta = 0.5$ spreads the error and roughly matches the additive memory."
      readouts={[
        { label: '$d$', value: String(d) },
        { label: 'attention', value: formatNumber(r.attention[i]) },
        { label: 'linear attention', value: formatNumber(r.linear[i]) },
        { label: 'delta rule', value: formatNumber(r.delta[i]) },
        { label: 'attention cache, numbers', value: `2Nd = ${2 * pairs * d}` },
        { label: 'recurrent state, numbers', value: `d² = ${d * d}` },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 280}
        narrowAspect={720 / 400}
        build={build}
        overlay={
          <DraggableLine
            colour={t.tab3}
            axis="x"
            value={d}
            min={2}
            max={64}
            label="d"
            onChange={(x) => set({ d: Math.min(64, Math.max(2, x)) })}
          />
        }
      />
    </FigureFrame>
  )
}
