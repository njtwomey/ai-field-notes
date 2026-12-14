import { useCallback, useMemo, useState } from 'react'
import { cartesian, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useJob,
  useParams,
  useTokens,
  useHeldRange,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { fitRange } from 'omai-render/figure'
import { contentStage } from '@/workers/stage'
import { groupedPoints } from '../../_shared/charts'
import { manifold, type DatasetId, type MethodId } from '../../_shared/manifold'
import { EXPLORER_N, SCORE_K, type ExplorerInput, type ExplorerResult } from './method-explorer.stage'

const DATASETS = [
  { value: 'swiss-roll', label: 'Swiss roll' },
  { value: 's-curve', label: 'S-curve' },
  { value: 'moons', label: 'two moons' },
  { value: 'blobs', label: 'blobs' },
  { value: 'circle', label: 'noisy circle' },
] as const

const METHODS = [
  { value: 'pca', label: 'PCA' },
  { value: 'mds', label: 'classical MDS' },
  { value: 'kpca', label: 'kernel PCA' },
  { value: 'isomap', label: 'Isomap' },
  { value: 'le', label: 'Laplacian eigenmaps' },
  { value: 'dm', label: 'diffusion map' },
  { value: 'tsne', label: 't-SNE' },
  { value: 'umap', label: 'UMAP' },
] as const satisfies readonly { value: MethodId; label: string }[]

type Method = MethodId

/** Uses of k by method: the neighbourhood graph, or the kernel width for kernel PCA. t-SNE uses perplexity 30. */
const USES_K: Record<Method, boolean> = {
  pca: false,
  mds: false,
  kpca: true,
  isomap: true,
  le: true,
  dm: true,
  tsne: false,
  umap: true,
}

/** Points in three bands of the intrinsic coordinate, or by cluster label: a group index per point and the names. */
function colouring(t: number[], labelled: boolean): { group: number[]; names: string[] } {
  if (labelled) return { group: t, names: [...new Set(t)].sort().map((g) => `cluster ${g + 1}`) }
  const sorted = [...t].sort((a, b) => a - b)
  const cut1 = sorted[Math.floor(t.length / 3)]
  const cut2 = sorted[Math.floor((2 * t.length) / 3)]
  return {
    group: t.map((v) => (v < cut1 ? 0 : v < cut2 ? 1 : 2)),
    names: ['first third', 'middle third', 'last third'],
  }
}

const NO_EMBEDDING: number[][] = []

/** The last finished embedding, kept on screen while the next one runs in the stage worker. */
function useEmbedding(input: ExplorerInput) {
  const stages = useMemo(
    () => [
      contentStage<undefined, ExplorerResult>({
        name: 'embedding',
        module: 'dimensionality-reduction/method-explorer',
        fn: 'methodExplorer',
        input: () => input,
      }),
    ],
    [input],
  )
  const run = useJob<ExplorerResult>({ stages, inputs: [input] })
  const [last, setLast] = useState<ExplorerResult | undefined>(undefined)
  const finished = run.phase === 'done' ? run.result : undefined
  if (finished !== undefined && finished !== last) setLast(finished)
  return { result: finished ?? last, running: run.phase === 'running' }
}

export function MethodExplorer() {
  const { values: state, set } = useParams({ dataset: 'swiss-roll' as DatasetId, method: 'isomap' as Method, k: 5 })
  const tk = useTokens()
  const data = useMemo(() => {
    const m = manifold(state.dataset, EXPLORER_N)
    return { ...m, colours: colouring(m.t, m.labelled) }
  }, [state.dataset])
  const kUsed = USES_K[state.method] ? state.k : 0
  const input: ExplorerInput = useMemo(
    () => ({ dataset: state.dataset, method: state.method, k: kUsed }),
    [state.dataset, state.method, kUsed],
  )
  const { result, running } = useEmbedding(input)
  // The colours of the data set the shown embedding belongs to, which lags the controls while a new one runs.
  const shownDataset = result?.input.dataset ?? state.dataset
  const shownColours = useMemo(() => {
    const m = manifold(shownDataset, EXPLORER_N)
    return colouring(m.t, m.labelled)
  }, [shownDataset])
  const fit = { y: result?.y ?? NO_EMBEDDING, trust: result?.trust ?? Number.NaN, cont: result?.cont ?? Number.NaN }
  const [a, b] = data.view
  const view = useMemo(() => ({ x: data.x.map((p) => p[a]), y: data.x.map((p) => p[b]) }), [data, a, b])

  // Ranges hold per data set (and per embedding shown), with a 5% pad not rounded out to the next tick: the
  // embeddings of different methods and k have unrelated scales.
  const shownKey = result === undefined ? '' : `${result.input.dataset}/${result.input.method}/${result.input.k}`
  const xRange = useHeldRange(fitRange(view.x, undefined, 0.05, { nice: false }), state.dataset)
  const yRange = useHeldRange(fitRange(view.y, undefined, 0.05, { nice: false }), state.dataset)
  const xRange2 = useHeldRange(
    fitRange(
      fit.y.map((p) => p[0]),
      undefined,
      0.05,
      { nice: false },
    ),
    shownKey,
  )
  const yRange2 = useHeldRange(
    fitRange(
      fit.y.map((p) => p[1]),
      undefined,
      0.05,
      { nice: false },
    ),
    shownKey,
  )

  const buildData = useCallback(
    (fig: Figure) =>
      cartesian([points(groupedPoints(tk, view.x, view.y, data.colours.group, data.colours.names))], {
        figure: fig,
        x: { label: `x${'₁₂₃'[a]}`, limits: xRange },
        y: { label: `x${'₁₂₃'[b]}`, limits: yRange },
      }),
    [view, data, a, b, xRange, yRange, tk],
  )
  const buildEmbedding = useCallback(
    (fig: Figure) =>
      cartesian(
        // A disconnected Isomap graph gives no embedding: draw the empty axes.
        fit.y.length === 0
          ? []
          : [
              points(
                groupedPoints(
                  tk,
                  fit.y.map((p) => p[0]),
                  fit.y.map((p) => p[1]),
                  shownColours.group,
                  shownColours.names,
                ),
              ),
            ],
        { figure: fig, x: { label: 'embedding 1', limits: xRange2 }, y: { label: 'embedding 2', limits: yRange2 } },
      ),
    [fit.y, shownColours, xRange2, yRange2, tk],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Eight methods on five data sets"
      controls={
        <>
          <Select label="data" value={state.dataset} options={DATASETS} onChange={(dataset) => set({ dataset })} />
          <Select label="method" value={state.method} options={METHODS} onChange={(method) => set({ method })} />
          <NumberField
            label="k (neighbours)"
            value={state.k}
            onChange={(k) => set({ k })}
            min={4}
            max={20}
            step={1}
            integer
          />
        </>
      }
      caption={
        <>
          240 points in three dimensions, from omai's Swiss roll (its height scaled to 10), S-curve, moons and blob
          generators, and a tilted noisy circle; every embedding is an omai-engine call, run in a background worker.
          Left: the data seen along two of its axes. Right: the two-dimensional embedding. Colour marks the intrinsic
          coordinate (position along the roll, the S or the circle, in thirds) or the cluster. On the Swiss roll, PCA
          and classical MDS (identical here) flatten the layers onto each other; Isomap unrolls the sheet into a long
          strip ordered by colour for k = 4 and 5 (a few points of the middle third stray from it) and folds it once
          edges jump between layers, from k = 6; its neighbour graph is disconnected on the blobs for every k, and on
          the moons for k below 8, and then it returns no embedding; Laplacian eigenmaps and diffusion maps order the
          points along the roll but bend the sheet into an arc. t-SNE and UMAP keep neighbourhoods but not the shape.
          Diffusion maps here use the same k-nearest-neighbour graph; kernel PCA uses a Gaussian kernel of width twice
          the mean distance to the k-th neighbour.
        </>
      }
      readouts={[
        { label: `trustworthiness (k = ${SCORE_K})`, value: formatNumber(fit.trust) },
        { label: `continuity (k = ${SCORE_K})`, value: formatNumber(fit.cont) },
        { label: 'uses k', value: USES_K[state.method] ? 'yes' : 'no' },
        ...(result?.input.method === 'isomap'
          ? [{ label: 'graph', value: result.connected ? 'connected' : 'disconnected' }]
          : []),
        { label: 'status', value: running ? 'embedding…' : 'done' },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={720 / 320} narrowAspect={350 / 320} build={buildData} />
        <ResponsiveChart className="min-w-0" aspect={720 / 320} narrowAspect={350 / 320} build={buildEmbedding} />
      </div>
    </FigureFrame>
  )
}
