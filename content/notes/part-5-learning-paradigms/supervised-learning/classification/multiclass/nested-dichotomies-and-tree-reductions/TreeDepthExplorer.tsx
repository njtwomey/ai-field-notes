import { useCallback, useMemo } from 'react'
import { cartesian, histogram, lines } from 'omai-render/charts'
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
import { formatNumber } from 'omai-render/theme'
import { entropy, expectedLength, huffman } from 'omai-engine/information'
import { item } from 'omai-engine/tensor'

type KChoice = '4' | '8' | '16' | '32' | '64'
const K_OPTIONS: { value: KChoice; label: string }[] = (['4', '8', '16', '32', '64'] as const).map((k) => ({
  value: k,
  label: k,
}))

const S_MAX = 3
const S_STEP = 0.05
const S_GRID = Array.from({ length: Math.round(S_MAX / S_STEP) + 1 }, (_, i) => Number((i * S_STEP).toFixed(2)))
const snapS = (v: number) => Number((Math.round(Math.min(S_MAX, Math.max(0, v)) / S_STEP) * S_STEP).toFixed(2))

/** Zipf class frequencies: pi_k proportional to k^(-s), for k = 1..K. */
function zipf(K: number, s: number): number[] {
  const w = Array.from({ length: K }, (_, k) => Math.pow(k + 1, -s))
  const total = w.reduce((a, v) => a + v, 0)
  return w.map((v) => v / total)
}

/** The Huffman tree's leaf depths (its codeword lengths), its expected depth and the entropy, from the engine. */
function evaluate(K: number, s: number) {
  const p = zipf(K, s)
  const code = huffman(p)
  return {
    p,
    depths: [...code.lengths],
    huffman: expectedLength(code, p),
    entropy: item(entropy(p, { base: 2 })),
    balanced: Math.log2(K),
  }
}

/**
 * Expected classifier evaluations per prediction for a balanced tree and a Huffman tree over K classes with Zipf
 * frequencies, against the entropy lower bound and the entropy + 1 upper bound on the Huffman tree.
 */
export function TreeDepthExplorer() {
  const t = useTokens()
  const { values: state, set } = useParams({ kChoice: '16' as KChoice, s: 1 })
  const K = Number(state.kChoice)

  const rows = useMemo(() => S_GRID.map((v) => evaluate(K, v)), [K])
  const now = useMemo(() => evaluate(K, state.s), [K, state.s])

  const buildCost = useCallback(
    (fig: Figure) => {
      const top = Math.max(...rows.map((r) => Math.max(r.balanced, r.entropy + 1, r.huffman)))
      return cartesian(
        [
          lines([
            { name: 'balanced tree', x: S_GRID, y: rows.map((r) => r.balanced), colour: t.tab0 },
            { name: 'Huffman tree', x: S_GRID, y: rows.map((r) => r.huffman), colour: t.tab1 },
            { name: 'entropy $H$', x: S_GRID, y: rows.map((r) => r.entropy), colour: t.tab2 },
            { name: '$H + 1$', x: S_GRID, y: rows.map((r) => r.entropy + 1), colour: t.tab2, dash: 'dashed' },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'Zipf exponent $s$', limits: [0, S_MAX] },
          y: { label: 'evaluations per prediction', limits: [0, top * 1.05] },
        },
      )
    },
    [rows, t],
  )

  const buildDepths = useCallback(
    (fig: Figure) => {
      const ranks = now.depths.map((_, k) => k + 1)
      const top = Math.max(...now.depths, now.balanced)
      return cartesian(
        [
          histogram(ranks, {
            bins: ranks.flatMap((k) => [k - 0.4, k + 0.4]),
            weights: now.depths,
            name: 'Huffman depth of class $k$',
            colour: t.tab1,
            opacity: 1,
          }),
          lines([
            {
              name: 'balanced depth',
              x: [0.5, K + 0.5],
              y: [now.balanced, now.balanced],
              colour: t.tab0,
              dash: 'dashed',
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'class $k$, most frequent first', limits: [0.5, K + 0.5] },
          y: { label: 'depth', limits: [0, top * 1.1] },
        },
      )
    },
    [now, K, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Expected depth of balanced and Huffman trees"
      caption="Class $k$ of $K$ occurs with frequency proportional to $k^{-s}$. The top chart shows the expected number of node classifiers evaluated per prediction, when predictions follow the class frequencies, as the skew $s$ grows; drag the vertical line (or use the slider) to set $s$. The balanced tree always costs $\log_2 K$. The Huffman tree stays between the entropy $H$ and $H + 1$ and falls with $H$ as the frequencies become skewed. The bottom chart shows each class's Huffman depth at the chosen $s$: frequent classes get short paths, rare ones long paths."
      controls={
        <>
          <Select
            label="number of classes $K$"
            value={state.kChoice}
            options={K_OPTIONS}
            onChange={(v) => set({ kChoice: v })}
          />
          <NumberField
            label="Zipf exponent $s$"
            value={state.s}
            onChange={(v) => set({ s: v })}
            min={0}
            max={S_MAX}
            step={S_STEP}
          />
        </>
      }
      readouts={[
        { label: 'entropy $H$ (bits)', value: formatNumber(now.entropy) },
        { label: 'Huffman expected depth', value: formatNumber(now.huffman) },
        { label: 'balanced depth', value: formatNumber(now.balanced) },
        { label: 'most frequent class', value: formatNumber(now.p[0]) },
      ]}
    >
      <div className="flex flex-col gap-2">
        <ResponsiveChart
          aspect={720 / 280}
          narrowAspect={1.4}
          build={buildCost}
          overlay={
            <DraggableLine
              colour={t.tab3}
              axis="x"
              value={state.s}
              min={0}
              max={S_MAX}
              step={S_STEP}
              label="Zipf exponent $s$"
              onChange={(v) => set({ s: snapS(v) })}
            />
          }
        />
        <ResponsiveChart aspect={720 / 200} narrowAspect={2} build={buildDepths} />
      </div>
    </FigureFrame>
  )
}
