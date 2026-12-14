import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'

type Preset = 'one' | 'two'

// Five items; item 1 is relevant and its score is the one the reader moves. The other scores stay fixed.
const OTHERS = [1.2, 0.5, -0.2, -0.9]
const LABELS: Record<Preset, number[]> = { one: [1, 0, 0, 0, 0], two: [1, 0, 1, 0, 0] }
const PRESET_LABEL: Record<Preset, string> = { one: 'one relevant item', two: 'two relevant items' }
const X_MIN = -3
const X_MAX = 3
const GRID = Array.from({ length: 301 }, (_, k) => X_MIN + (k * (X_MAX - X_MIN)) / 300)
const X_RANGE: [number, number] = [X_MIN, X_MAX]
const Y_RANGE: [number, number] = [0, 1.02]
const PRESETS: { value: Preset; label: string }[] = (Object.keys(LABELS) as Preset[]).map((p) => ({
  value: p,
  label: PRESET_LABEL[p],
}))
const snap = (v: number) => Math.min(X_MAX, Math.max(X_MIN, Number((Math.round(v / 0.01) * 0.01).toFixed(2))))

const sigmoid = (z: number) => 1 / (1 + Math.exp(-z))

/** Metrics and smooth surrogates of one binary-labelled list, as functions of the scores. */
function evaluate(s: number[], y: number[], temperature: number) {
  const n = s.length
  // Rank 1 is the top; ties count against the item, so the metrics never overstate the ranking.
  const rank = s.map((si, i) => 1 + s.reduce((a, sj, j) => a + (j !== i && sj >= si ? 1 : 0), 0))
  const relevant = y.flatMap((v, i) => (v > 0 ? [i] : []))
  const idcg = relevant.reduce((a, _, k) => a + 1 / Math.log2(k + 2), 0)
  const ndcg = relevant.reduce((a, i) => a + 1 / Math.log2(1 + rank[i]), 0) / idcg
  const rr = Math.max(...relevant.map((i) => 1 / rank[i]))
  const m = Math.max(...s)
  const logZ = m + Math.log(s.reduce((a, v) => a + Math.exp(v - m), 0))
  // Softmax cross-entropy with the target spread evenly over the relevant items.
  const loss = relevant.reduce((a, i) => a + (logZ - s[i]), 0) / relevant.length
  const approxRank = s.map((si, i) => s.reduce((a, sj, j) => a + (j !== i ? sigmoid((sj - si) / temperature) : 0), 1))
  const approxNdcg = relevant.reduce((a, i) => a + 1 / Math.log2(1 + approxRank[i]), 0) / idcg
  return { rank: rank[0], ndcg, rr, bound: Math.exp(-loss), loss, approxNdcg, n }
}

/**
 * NDCG and reciprocal rank step as one relevant item's score passes the others, while the softmax cross-entropy bound
 * exp(−L) and ApproxNDCG change smoothly. The bound stays below both metrics everywhere.
 */
export function MetricSteps() {
  const t = useTokens()
  const { values, set } = useParams({ score: -0.5, temperature: 0.5, preset: 'one' as Preset })
  const { score, temperature, preset } = values
  const y = LABELS[preset]

  const rows = useMemo(() => GRID.map((x) => evaluate([x, ...OTHERS], y, temperature)), [y, temperature])
  const now = useMemo(() => evaluate([score, ...OTHERS], y, temperature), [score, y, temperature])

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'NDCG', x: GRID, y: rows.map((r) => r.ndcg), colour: t.tab0 },
            { name: 'reciprocal rank', x: GRID, y: rows.map((r) => r.rr), colour: t.tab1 },
            { name: 'ApproxNDCG', x: GRID, y: rows.map((r) => r.approxNdcg), colour: t.tab2 },
            {
              name: '$\\exp(-L)$, softmax cross-entropy bound',
              x: GRID,
              y: rows.map((r) => r.bound),
              colour: t.tab3,
              dash: 'dashed',
            },
          ]),
          points([{ name: 'other items’ scores', x: OTHERS, y: OTHERS.map(() => 0.02), colour: t.muted }]),
        ],
        { figure: fig, x: { label: 'score of item 1', limits: X_RANGE }, y: { label: 'value', limits: Y_RANGE } },
      ),
    [rows, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Metrics step, surrogates slide"
      controls={
        <>
          <NumberField
            label="score of item 1"
            value={score}
            onChange={(v) => set({ score: v })}
            min={X_MIN}
            max={X_MAX}
            step={0.01}
          />
          <NumberField
            label="ApproxNDCG temperature $T$"
            value={temperature}
            onChange={(v) => set({ temperature: v })}
            min={0.05}
            max={2}
            step={0.05}
          />
          <Choice label="labels" value={preset} options={PRESETS} onChange={(v) => set({ preset: v })} />
        </>
      }
      readouts={[
        { label: 'rank of item 1', value: `${now.rank} of ${now.n}` },
        { label: 'NDCG', value: formatNumber(now.ndcg) },
        { label: 'reciprocal rank', value: formatNumber(now.rr) },
        { label: 'softmax CE L', value: formatNumber(now.loss) },
        { label: 'exp(−L)', value: formatNumber(now.bound) },
        { label: 'ApproxNDCG', value: formatNumber(now.approxNdcg) },
      ]}
      caption="Five items; item 1 is relevant and the grey marks show the fixed scores of the other four. Drag the vertical line (or use the slider) to move item 1's score. NDCG and reciprocal rank change only when item 1 passes another item, so their gradient is zero between the jumps. The softmax cross-entropy bound $\exp(-L)$ (dashed) rises smoothly and stays below both metrics. ApproxNDCG replaces each rank indicator by a sigmoid: a small temperature tracks NDCG closely but flattens between the jumps, a large one is smooth but biased."
    >
      <ResponsiveChart
        aspect={720 / 320}
        narrowAspect={1.3}
        build={build}
        overlay={
          <DraggableLine
            colour={t.tab4}
            axis="x"
            value={score}
            onChange={(v) => set({ score: snap(v) })}
            min={X_MIN}
            max={X_MAX}
            step={0.01}
            label="score of item 1"
          />
        }
      />
    </FigureFrame>
  )
}
