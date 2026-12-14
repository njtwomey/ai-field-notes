import { useCallback, useMemo, useState } from 'react'
import palette from '@design/palette.json'
import { cartesian, heatmap, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useJob,
  useParams,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import type { CoRankingData, CoRankingInput, CoRankingMethod, CoRankingResult } from './coranking.stage'

const N = 240
const BIN = 10
const K_MAX = 80

const DATASETS = [
  { value: 'swiss-roll', label: 'Swiss roll' },
  { value: 'blobs', label: 'blobs' },
] as const

const METHODS = [
  { value: 'pca', label: 'PCA' },
  { value: 'isomap', label: 'Isomap' },
  { value: 'eigenmaps', label: 'Laplacian eigenmaps' },
  { value: 'tsne', label: 't-SNE' },
  { value: 'umap', label: 'UMAP' },
] as const

const KS = Array.from({ length: K_MAX }, (_, i) => i + 1)

export function CoRanking() {
  const { values: state, set } = useParams({
    dataset: 'swiss-roll' as CoRankingData,
    method: 'pca' as CoRankingMethod,
    k: 10,
  })
  const tk = useTokens()
  const input: CoRankingInput = useMemo(
    () => ({ data: state.dataset, method: state.method, n: N, bin: BIN, kMax: K_MAX }),
    [state.dataset, state.method],
  )
  const stages = useMemo(
    () => [
      contentStage<undefined, CoRankingResult>({
        name: 'embedding and ranking',
        module: 'evaluating-embeddings/coranking',
        fn: 'coRanking',
        input: () => input,
      }),
    ],
    [input],
  )
  const job = useJob<CoRankingResult>({ stages, inputs: [input] })
  const [last, setLast] = useState<CoRankingResult | undefined>(undefined)
  const finished = job.phase === 'done' ? job.result : undefined
  if (finished !== undefined && finished !== last) setLast(finished)
  const result = finished ?? last
  const curves = result?.curves ?? []
  const now = curves[state.k - 1]

  const surface = useMemo(
    () =>
      result && result.z.length > 0
        ? [
            heatmap(result.z, {
              x: result.centres,
              y: result.centres,
              smooth: 'cells',
              ramp: palette.sequential,
              label: '$\\log_{10}(1 + \\text{pairs})$',
            }),
          ]
        : [],
    [result],
  )
  const buildMatrix = useCallback(
    (fig: Figure) =>
      cartesian(surface, {
        figure: fig,
        x: { label: 'rank in embedding', limits: [0, N - 1] },
        y: { label: 'rank in data', limits: [0, N - 1] },
      }),
    [surface],
  )
  const buildCurves = useCallback(
    (fig: Figure) =>
      cartesian(
        curves.length === 0
          ? []
          : [
              lines([
                { name: 'trustworthiness', x: KS, y: curves.map((c) => c.trustworthiness), colour: tk.tab0, width: 2 },
                { name: 'continuity', x: KS, y: curves.map((c) => c.continuity), colour: tk.tab1, width: 2 },
                { name: 'neighbours kept', x: KS, y: curves.map((c) => c.kept), colour: tk.tab2, width: 2 },
              ]),
            ],
        { figure: fig, x: { label: '$K$', limits: [1, K_MAX] }, y: { label: 'quality', limits: [0, 1] } },
      ),
    [curves, tk],
  )
  const stale = job.phase === 'running'
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Co-ranking matrix and rank-based quality"
      controls={
        <>
          <Select label="data" value={state.dataset} options={DATASETS} onChange={(dataset) => set({ dataset })} />
          <Select label="method" value={state.method} options={METHODS} onChange={(method) => set({ method })} />
          <NumberField
            label="$K$ (neighbourhood size)"
            value={state.k}
            onChange={(k) => set({ k })}
            min={1}
            max={K_MAX}
            step={1}
            integer
          />
        </>
      }
      caption={`Left: the co-ranking matrix of 240 points, binned in blocks of 10 ranks and coloured by $\\log_{10}(1 + \\text{count})$. Row, counted from the bottom: rank of a neighbour in the data; column: its rank in the embedding. A perfect embedding puts every pair on the diagonal. Mass above the diagonal in the left columns is intruders (close in the embedding, far in the data); mass to the right in the bottom rows is extrusions. Right: trustworthiness (blue), continuity (orange) and the fraction of $K$ nearest neighbours kept (green), against $K$. Drag the vertical line to change $K$. Every method is the omai-engine one: Isomap and Laplacian eigenmaps on 6 neighbours, UMAP on 10, t-SNE at perplexity 30. On the Swiss roll, Isomap, t-SNE and UMAP beat PCA for small $K$ and lose to it for large $K$: a large neighbourhood in the data includes points on the next layer of the roll, which a correct unrolling moves far away. On the blobs, t-SNE and UMAP keep small neighbourhoods best, and Isomap has no embedding: the 6-nearest-neighbour graph falls into two pieces, the far blob and the other two, and no geodesic distance joins them.${
        result?.error ? ` (${METHODS.find((m) => m.value === result.input.method)?.label}: ${result.error}.)` : ''
      }`}
      readouts={[
        { label: 'trustworthiness $T(K)$', value: now ? formatNumber(now.trustworthiness) : '–' },
        { label: 'continuity $C(K)$', value: now ? formatNumber(now.continuity) : '–' },
        { label: 'neighbours kept $Q_{NX}(K)$', value: now ? formatNumber(now.kept) : '–' },
      ]}
    >
      <div className={stale ? 'grid gap-4 opacity-60 transition-opacity md:grid-cols-2' : 'grid gap-4 md:grid-cols-2'}>
        <ResponsiveChart className="min-w-0" aspect={720 / 340} narrowAspect={350 / 340} build={buildMatrix} />
        <ResponsiveChart
          className="min-w-0"
          aspect={720 / 340}
          narrowAspect={350 / 340}
          build={buildCurves}
          overlay={
            <DraggableLine
              colour={tk.tab3}
              axis="x"
              value={state.k}
              onChange={(k) => set({ k })}
              min={1}
              max={K_MAX}
              step={1}
              label="$K$"
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
