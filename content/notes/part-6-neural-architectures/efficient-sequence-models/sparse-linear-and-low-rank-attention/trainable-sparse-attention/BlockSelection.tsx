import { useCallback, useMemo } from 'react'
import palette from '@design/palette.json'
import { attention } from 'omai-engine/nn'
import { Generator } from 'omai-engine/random'
import { fromStorage, toArray } from 'omai-engine/tensor'
import { cartesian, heatmap, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  Toggle,
  useParams,
  useTokens,
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { attentionCost } from '../../_shared/attention-costs'
import { blockScores, blockSparseMask, capturedWeight, selectBlocks } from '../../_shared/block-selection'

const N = 64
const D = 8
const RUN = 8
const TOPICS = 4
const LENGTHS = Array.from({ length: 41 }, (_, i) => Math.round(2 ** (10 + i / 4)))

/**
 * A sequence of N tokens in runs of RUN tokens, each run on one of TOPICS topics drawn at random. A token's query and
 * key are its topic's centre plus noise, scaled to unit length, so a query attends mostly to earlier runs on its topic.
 */
function tokens() {
  const s = new Generator(31)
  const centres = toArray(s.normal([TOPICS, D])) as number[][]
  const topicOfRun = Array.from(s.integers(0, TOPICS, [N / RUN]).data)
  const noiseQ = toArray(s.normal([N, D])) as number[][]
  const noiseK = toArray(s.normal([N, D])) as number[][]
  const make = (z: number[], i: number) => {
    const v = z.map((x, t) => centres[topicOfRun[Math.floor(i / RUN)]][t] + 0.7 * x)
    const r = Math.hypot(...v)
    return v.map((x) => x / r)
  }
  return { q: noiseQ.map(make), k: noiseK.map(make) }
}

/**
 * Grid lines between blocks of B positions over an N × N raster, as one NaN-broken curve in chart coordinates (rows are
 * drawn with query 0 at the top: chart y = N − 1 − i).
 */
function blockLines(B: number) {
  const x: number[] = []
  const y: number[] = []
  for (let b = B; b < N; b += B) {
    x.push(b - 0.5, b - 0.5, Number.NaN, -0.5, N - 0.5, Number.NaN)
    y.push(-0.5, N - 0.5, Number.NaN, N - 0.5 - b, N - 0.5 - b, Number.NaN)
  }
  return { x, y }
}

const BLOCK_SIZES: { value: 4 | 8 | 16; label: string }[] = [
  { value: 4, label: '4' },
  { value: 8, label: '8' },
  { value: 16, label: '16' },
]
const POS = Array.from({ length: N }, (_, i) => i)
const ROW_LABEL = (v: number) => formatNumber(N - 1 - v)

/** Each query picks its blocks of keys from block scores; the kept blocks against the full attention weights. */
export function BlockSelection() {
  const t = useTokens()
  const { values: state, set } = useParams({
    blockSize: 8 as 4 | 8 | 16,
    topK: 2,
    current: true as boolean,
    first: false as boolean,
    beta: 6,
    query: 60,
  })
  const { blockSize, topK, current, first, beta, query } = state
  const { q, k } = useMemo(() => tokens(), [])

  const full = useMemo(
    () => toArray(attention(q, k, k, { causal: true, scale: beta }).weights) as number[][],
    [q, k, beta],
  )
  const sel = useMemo(() => {
    const scores = blockScores(q, k, blockSize, { scale: beta })
    const kept = selectBlocks(scores, blockSize, { topK, current, first })
    const mask = blockSparseMask(N, blockSize, kept)
    // Rows with no kept key (own block off and nothing chosen) keep their own key, so the softmax is defined.
    for (let i = 0; i < N; i++) if (!mask[i].some((v) => v)) mask[i][i] = 1
    const allowed = fromStorage(Uint8Array.from(mask.flat()), [N, N], 'bool')
    const sparse = toArray(attention(q, k, k, { mask: allowed, scale: beta }).weights) as number[][]
    const captured = capturedWeight(full, mask)
    const pairs = mask.reduce((a, row) => a + row.reduce((s, v) => s + v, 0), 0)
    return { scores, kept, mask, sparse, captured, pairs }
  }, [q, k, blockSize, topK, current, first, beta, full])

  const lines0 = useMemo(() => blockLines(blockSize), [blockSize])
  // Rows bottom to top (query 0 at the top of a plain axis).
  const fullGrid = useMemo(() => full.map((row, i) => row.map((x, j) => (j > i ? Number.NaN : x))).reverse(), [full])
  const sparseGrid = useMemo(
    () => sel.sparse.map((row, i) => row.map((x, j) => (sel.mask[i][j] ? x : Number.NaN))).reverse(),
    [sel],
  )
  const meanCaptured = sel.captured.reduce((a, b) => a + b, 0) / N
  const costs = useMemo(() => {
    const options = { headWidth: D, blockSize: 64, topK, window: (topK + 1) * 64 }
    return {
      full: LENGTHS.map((L) => attentionCost('full', L, options).multiplyAdds),
      window: LENGTHS.map((L) => attentionCost('window', L, options).multiplyAdds),
      block: LENGTHS.map((L) => attentionCost('block', L, options).multiplyAdds),
    }
  }, [topK])
  const i = Math.min(N - 1, Math.max(0, query))
  const visibleScores = sel.scores[i].map((s, b) =>
    Number.isFinite(s) ? `${b}: ${formatNumber(Math.round(s * 100) / 100)}` : null,
  )

  const fullSurface = useMemo(
    () =>
      heatmap(fullGrid, { x: POS, y: POS, smooth: 'cells', ramp: palette.sequential, range: [0, 1], label: 'weight' }),
    [fullGrid],
  )
  const sparseSurface = useMemo(
    () =>
      heatmap(sparseGrid, {
        x: POS,
        y: POS,
        smooth: 'cells',
        ramp: palette.sequential,
        range: [0, 1],
        label: 'weight',
      }),
    [sparseGrid],
  )
  const raster = useCallback(
    (surface: ReturnType<typeof heatmap>, title: string) => (fig: Figure) =>
      cartesian([surface, lines([{ ...lines0, colour: t.muted, width: 1 }])], {
        figure: fig,
        title,
        legend: false,
        x: { label: 'key position $j$', limits: [-0.5, N - 0.5] },
        y: { label: 'query position $i$', limits: [-0.5, N - 0.5], format: ROW_LABEL },
      }),
    [lines0, t],
  )
  const buildFull = useMemo(() => raster(fullSurface, 'full attention'), [raster, fullSurface])
  const buildSparse = useMemo(() => raster(sparseSurface, 'kept blocks'), [raster, sparseSurface])
  const buildShare = useCallback(
    (fig: Figure) =>
      cartesian([lines([{ name: 'share kept', x: POS, y: sel.captured, colour: t.tab0, markers: true }])], {
        figure: fig,
        title: 'weight kept per query',
        x: { label: 'query position $i$', limits: [0, N - 1] },
        y: { label: 'share of full weight kept', limits: [0, 1.05] },
      }),
    [sel, t],
  )
  const buildCost = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'full', x: LENGTHS, y: costs.full, colour: t.tab1 },
            { name: 'window, same keys', x: LENGTHS, y: costs.window, colour: t.tab2 },
            { name: 'block selection', x: LENGTHS, y: costs.block, colour: t.tab0 },
          ]),
        ],
        {
          figure: fig,
          title: 'cost',
          x: { label: 'sequence length $n$', scale: 'log', limits: [LENGTHS[0], LENGTHS[LENGTHS.length - 1]] },
          y: { label: 'multiply-adds per head ($d = 8$)', scale: 'log' },
        },
      ),
    [costs, t],
  )
  const pick = (
    <DraggableLine
      colour={t.tab3}
      axis="y"
      value={N - 1 - i}
      min={0}
      max={N - 1}
      step={1}
      label="query"
      onChange={(y) => set({ query: Math.round(Math.min(N - 1, Math.max(0, N - 1 - y))) })}
    />
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Choosing blocks of keys per query"
      controls={
        <>
          <Choice
            label="block size $B$"
            value={blockSize}
            options={BLOCK_SIZES}
            onChange={(v) => set({ blockSize: v })}
          />
          <NumberField
            label="blocks chosen $k$"
            value={topK}
            onChange={(v) => set({ topK: v })}
            min={0}
            max={8}
            integer
            ladder={[0, 1, 2, 4]}
          />
          <Toggle label="always keep own block" value={current} onChange={(v) => set({ current: v })} />
          <Toggle label="always keep first block" value={first} onChange={(v) => set({ first: v })} />
          <NumberField
            label="sharpness $\beta$"
            value={beta}
            onChange={(v) => set({ beta: v })}
            min={1}
            max={12}
            step={0.5}
          />
          <NumberField
            label="query $i$"
            value={query}
            onChange={(v) => set({ query: v })}
            min={0}
            max={N - 1}
            integer
          />
        </>
      }
      caption="Sixty-four tokens in runs of eight, each run on one of four topics; a query attends mostly to earlier runs on its own topic. Top left: the full causal softmax weights, with the block grid. Top right: the weights after each query keeps its own block and the $k$ blocks whose mean key scores highest against it, renormalised over the kept keys; empty cells are never scored. Bottom left: the share of each query's full softmax weight that falls in its kept blocks. Bottom right: the cost of one head against length for full attention, a window of the same number of keys, and block selection with blocks of 64 (the scoring of block summaries keeps a small $n^2$ term). Drag the horizontal line to pick a query; set the block size, the number of chosen blocks, the fixed blocks and the sharpness."
      readouts={[
        { label: `query ${i}: kept blocks`, value: sel.kept[i].join(', ') },
        { label: `query ${i}: block scores`, value: visibleScores.filter((x) => x !== null).join(' · ') },
        { label: `query ${i}: weight kept`, value: formatNumber(Math.round(sel.captured[i] * 1000) / 1000) },
        { label: 'mean weight kept', value: formatNumber(Math.round(meanCaptured * 1000) / 1000) },
        { label: 'scores computed', value: `${sel.pairs} of ${(N * (N + 1)) / 2} causal pairs` },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={1.05} narrowAspect={1.2} build={buildFull} overlay={pick} />
        <ResponsiveChart className="min-w-0" aspect={1.05} narrowAspect={1.2} build={buildSparse} overlay={pick} />
        <ResponsiveChart className="min-w-0" aspect={1.6} narrowAspect={1.8} build={buildShare} />
        <ResponsiveChart className="min-w-0" aspect={1.6} narrowAspect={1.8} build={buildCost} />
      </div>
    </FigureFrame>
  )
}
