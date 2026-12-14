import { useCallback, useMemo } from 'react'
import palette from '@design/palette.json'
import { attention } from 'omai-engine/nn'
import { svd, type SvdResult } from 'omai-engine/numerics/linalg'
import { matmul, mul, sliceAxis, toArray, toFlat } from 'omai-engine/tensor'
import { cartesian, heatmap, lines, points } from 'omai-render/charts'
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
import {
  angularRotations,
  linformerMatrix,
  lshAttentionMatrix,
  nystromMatrix,
  rowTotalVariation,
  segmentMeans,
  topicTokens,
} from '../../_shared/approximate-attention'

const N = 128
const D = 16
const RANKS = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64]
const BUCKETS = [2, 4, 8, 16, 32, 64]

/** The best rank-r approximation of a matrix from its SVD (Eckart–Young), as rows. */
const lowRankAt = ({ u, s, vh }: SvdResult, r: number) =>
  toArray(matmul(mul(sliceAxis(u, 1, 0, r), sliceAxis(s, 0, 0, r)), sliceAxis(vh, 0, 0, r))) as number[][]

type Structure = 'four' | 'eight' | 'none'
type Method = 'svd' | 'linformer' | 'nystrom' | 'lsh'

const TOPICS: Record<Structure, number> = { four: 4, eight: 8, none: 0 }
const STRUCTURES: { value: Structure; label: string }[] = [
  { value: 'four', label: 'four topics in runs' },
  { value: 'eight', label: 'eight topics in runs' },
  { value: 'none', label: 'no structure' },
]
const METHODS: { value: Method; label: string }[] = [
  { value: 'svd', label: 'best rank $k$ (SVD)' },
  { value: 'linformer', label: 'Linformer, pooled' },
  { value: 'nystrom', label: 'Nyström' },
  { value: 'lsh', label: 'LSH buckets' },
]
const POS = Array.from({ length: N }, (_, i) => i)
/** Rows are drawn with query 0 at the top of a plain axis (chart y = N − 1 − i); ticks are labelled back to i. */
const ROW_LABEL = (v: number) => formatNumber(N - 1 - v)

/** The attention matrix of 128 tokens and its low-rank and hashing approximations, scored by misplaced weight. */
export function LowRankHashing() {
  const t = useTokens()
  const { values: state, set } = useParams({
    structure: 'four' as Structure,
    beta: 6,
    budget: 8,
    rounds: 2,
    method: 'linformer' as Method,
  })
  const { structure, beta, budget, rounds, method } = state

  const base = useMemo(() => {
    const { q, k } = topicTokens(5, N, D, TOPICS[structure], 0.6)
    const P = toArray(attention(q, k, k, { scale: beta }).weights) as number[][]
    const series = svd(P)
    const curves = RANKS.map((r) => ({
      svd: rowTotalVariation(lowRankAt(series, r), P),
      linformer: rowTotalVariation(linformerMatrix(q, k, beta, segmentMeans(N, r)), P),
      nystrom: rowTotalVariation(nystromMatrix(q, k, beta, r), P),
    }))
    return { q, k, P, series, singularValues: Array.from(toFlat(series.s)), curves }
  }, [structure, beta])

  const lsh = useMemo(
    () =>
      [...BUCKETS].reverse().map((b) => {
        const res = lshAttentionMatrix(base.q, base.k, beta, angularRotations(9, D, b, rounds))
        return { buckets: b, keys: res.keysPerQuery, tv: rowTotalVariation(res.weights, base.P), weights: res.weights }
      }),
    [base, beta, rounds],
  )

  const k = Math.min(64, Math.max(1, Math.round(budget)))
  const nearestLsh = lsh.reduce((best, x) =>
    Math.abs(Math.log(x.keys / k)) < Math.abs(Math.log(best.keys / k)) ? x : best,
  )
  const approx = useMemo(() => {
    switch (method) {
      case 'svd':
        return lowRankAt(base.series, k)
      case 'linformer':
        return linformerMatrix(base.q, base.k, beta, segmentMeans(N, k))
      case 'nystrom':
        return nystromMatrix(base.q, base.k, beta, k)
      case 'lsh':
        return nearestLsh.weights
    }
  }, [method, base, beta, k, nearestLsh])
  const tvAt = rowTotalVariation(approx, base.P)

  const top = useMemo(() => Math.max(...base.P.flat()), [base])
  const sv = base.singularValues.slice(0, 64).map((v) => Math.max(v, 1e-12))
  const idx = sv.map((_, i) => i + 1)
  const label = { svd: 'best rank $k$', linformer: 'Linformer, pooled', nystrom: 'Nyström', lsh: 'LSH' }[method]

  const raster = useCallback(
    (z: number[][], title: string) => (fig: Figure) =>
      cartesian(
        [
          heatmap([...z].reverse(), {
            x: POS,
            y: POS,
            smooth: 'cells',
            ramp: palette.sequential,
            range: [0, top],
            label: 'weight',
          }),
        ],
        {
          figure: fig,
          title,
          x: { label: 'key position $j$', limits: [-0.5, N - 0.5] },
          y: { label: 'query position $i$', limits: [-0.5, N - 0.5], format: ROW_LABEL },
        },
      ),
    [top],
  )
  const buildExact = useMemo(() => raster(base.P, 'exact P'), [raster, base])
  const buildApprox = useMemo(() => raster(approx, `${label}, $k = ${k}$`), [raster, approx, label, k])
  const buildSpectrum = useCallback(
    (fig: Figure) =>
      cartesian([points([{ name: '$\\sigma_t$', x: idx, y: sv, colour: t.tab0 }])], {
        figure: fig,
        title: 'spectrum of $\\mathbf{P}$',
        x: { label: 'index $t$ (rank)', scale: 'log' },
        y: { label: 'singular value $\\sigma_t$', scale: 'log' },
      }),
    [idx, sv, t],
  )
  const buildError = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'best rank $k$',
              x: RANKS,
              y: base.curves.map((c) => c.svd),
              colour: t.fg,
              width: 2.5,
              markers: true,
            },
            {
              name: 'Linformer, pooled',
              x: RANKS,
              y: base.curves.map((c) => c.linformer),
              colour: t.tab0,
              markers: true,
            },
            { name: 'Nyström', x: RANKS, y: base.curves.map((c) => c.nystrom), colour: t.tab1, markers: true },
            {
              name: `LSH, ${rounds} round${rounds > 1 ? 's' : ''}`,
              x: lsh.map((l) => l.keys),
              y: lsh.map((l) => l.tv),
              colour: t.tab2,
              markers: true,
            },
          ]),
        ],
        {
          figure: fig,
          title: 'error against budget',
          x: { label: 'rank $k$, or keys scored per query', scale: 'log' },
          y: { label: 'share of weight misplaced', limits: [0, 1] },
        },
      ),
    [base, lsh, rounds, t],
  )
  const handle = (
    <DraggableLine
      colour={t.tab3}
      axis="x"
      value={k}
      min={1}
      max={64}
      label="$k$"
      onChange={(x) => set({ budget: Math.round(Math.min(64, Math.max(1, x))) })}
    />
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Low-rank and hashed approximations of an attention matrix"
      controls={
        <>
          <Select label="tokens" value={structure} options={STRUCTURES} onChange={(v) => set({ structure: v })} />
          <NumberField
            label="sharpness $\beta$"
            value={beta}
            onChange={(v) => set({ beta: v })}
            min={1}
            max={20}
            step={0.5}
          />
          <NumberField
            label="rank or keys per query $k$"
            value={budget}
            onChange={(v) => set({ budget: v })}
            min={1}
            max={64}
            integer
            ladder={[2, 4, 8, 16, 32]}
          />
          <NumberField
            label="hashing rounds $r$"
            value={rounds}
            onChange={(v) => set({ rounds: v })}
            min={1}
            max={8}
            integer
          />
          <Select label="approximation shown" value={method} options={METHODS} onChange={(v) => set({ method: v })} />
        </>
      }
      caption="128 tokens of width 16 whose queries and keys follow topics in runs, attention $\mathbf{P} = \mathrm{softmax}(\beta \mathbf{Q}\mathbf{K}^\top)$. Top left: $\mathbf{P}$. Top right: the chosen approximation at budget $k$. Bottom left: the singular values of $\mathbf{P}$; with $c$ topics, about $c$ are large and the rest small, so $\mathbf{P}$ is close to rank $c$, until a larger $\beta$ sharpens the attention and the tail rises. Bottom right: the share of each query's attention weight that each method puts in the wrong place ($\frac{1}{2} \sum_j |\hat{P}_{ij} - P_{ij}|$, averaged over queries) against its budget: the rank $k$ for the best rank-$k$ matrix (the floor for any rank-$k$ method), for Linformer with mean-pooling projections and for Nyström with segment-mean landmarks; the mean number of keys a query scores for LSH attention with 2 to 64 buckets and $r$ rounds. Nyström's matrix can have negative entries and leaves the chart when its landmark matrix is ill-conditioned. Drag the vertical line in either bottom panel to set $k$; set the token structure, the sharpness, the hashing rounds and the approximation shown."
      readouts={[
        { label: `${label}, $k = ${k}$: misplaced`, value: formatNumber(Math.round(tvAt * 1000) / 1000) },
        { label: '$\\sigma_{k+1} / \\sigma_1$', value: formatNumber(Math.round((1000 * (sv[k] ?? 0)) / sv[0]) / 1000) },
        {
          label: 'LSH nearest budget',
          value: `${nearestLsh.buckets} buckets, ${formatNumber(Math.round(nearestLsh.keys))} keys, ${formatNumber(Math.round(nearestLsh.tv * 1000) / 1000)}`,
        },
        { label: 'full attention', value: `${N} keys per query` },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={1.1} narrowAspect={1.2} build={buildExact} />
        <ResponsiveChart className="min-w-0" aspect={1.1} narrowAspect={1.2} build={buildApprox} />
        <ResponsiveChart className="min-w-0" aspect={1.3} narrowAspect={1.6} build={buildSpectrum} overlay={handle} />
        <ResponsiveChart className="min-w-0" aspect={1.3} narrowAspect={1.6} build={buildError} overlay={handle} />
      </div>
    </FigureFrame>
  )
}
