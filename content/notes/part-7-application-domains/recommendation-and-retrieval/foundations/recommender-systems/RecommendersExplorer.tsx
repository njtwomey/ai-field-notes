import { useCallback, useEffect, useMemo, useState } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  useJob,
  useParams,
  usePlayback,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import type { RecommenderKind, RecommenderRun } from './recommenders.stage'

const MODELS: { value: RecommenderKind; label: string }[] = [
  { value: 'bpr', label: 'BPR Matrix Factorisation (Bayesian pairwise ranking)' },
  { value: 'two-tower', label: 'Two-Tower Dual Encoder (MLP embeddings)' },
  { value: 'neural-collaborative-filtering', label: 'Neural Collaborative Filtering (NCF)' },
  { value: 'item-knn', label: 'Item-Item Collaborative Filtering (Cosine kNN)' },
  { value: 'popularity', label: 'Popularity Baseline (unpersonalised)' },
]
const FACTORS: { value: number; label: string }[] = [
  { value: 4, label: '4 factors' },
  { value: 8, label: '8 factors' },
  { value: 16, label: '16 factors' },
]
const MAP_RANGE: [number, number] = [-2.5, 2.5]

/** Interleaved [x0, y0, x1, y1, …] as x and y arrays. */
function coordinates(map: readonly number[] | null): { x: number[]; y: number[] } {
  if (!map) return { x: [], y: [] }
  const n = map.length / 2
  return { x: Array.from({ length: n }, (_, i) => map[2 * i]), y: Array.from({ length: n }, (_, i) => map[2 * i + 1]) }
}

export function RecommendersExplorer() {
  const t = useTokens()
  const { values, set } = useParams({ model: 'bpr' as RecommenderKind, factors: 8, epochs: 30 })
  const { model, factors, epochs } = values

  // Training runs in the stage worker; the last finished run stays drawn while the next one trains.
  const stages = useMemo(
    () => [
      contentStage<undefined, RecommenderRun>({
        name: 'training',
        module: 'recommender-systems/recommenders',
        fn: 'recommenderRun',
        input: () => ({ model, dimension: factors, epochs, stepSize: 0.02 }),
      }),
    ],
    [model, factors, epochs],
  )
  const job = useJob<RecommenderRun>({ stages, inputs: [model, factors, epochs] })
  const [run, setRun] = useState<RecommenderRun | undefined>(undefined)
  if (job.phase === 'done' && job.result !== undefined && job.result !== run) setRun(job.result)
  const stale = job.phase === 'running'

  const checkpoints = run?.checkpoints ?? []
  const playback = usePlayback(Math.max(1, checkpoints.length), { fps: 60 })
  const { seek, pause } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [run, pause, seek])
  const currentIdx = Math.min(playback.frame, Math.max(0, checkpoints.length - 1))
  const current = checkpoints[currentIdx] ?? null

  const history = run?.history ?? { epoch: [], recall: [], ndcg: [] }
  const curRecall = history.recall[currentIdx]
  const curNdcg = history.ndcg[currentIdx]

  const buildMap = useCallback(
    (fig: Figure) => {
      const users = coordinates(current?.userMap ?? null)
      const items = coordinates(current?.itemMap ?? null)
      const opacity = stale ? 0.4 : 1
      const sets = [
        ...(users.x.length ? [{ name: 'users', x: users.x, y: users.y, colour: t.tab1, size: 5, opacity }] : []),
        ...(items.x.length ? [{ name: 'items', x: items.x, y: items.y, colour: t.tab0, size: 4, opacity }] : []),
      ]
      return cartesian(sets.length ? [points(sets)] : [], {
        figure: fig,
        title: 'Joint PCA embedding space (users: orange, items: blue)',
        x: { label: 'Latent PC 1', limits: MAP_RANGE },
        y: { label: 'Latent PC 2', limits: MAP_RANGE },
      })
    },
    [current, stale, t],
  )
  const buildMetrics = useCallback(
    (fig: Figure) => {
      const opacity = stale ? 0.4 : 1
      return cartesian(
        [
          lines([
            {
              name: 'Recall@10',
              x: history.epoch,
              y: history.recall,
              colour: t.tab0,
              opacity,
              markers: history.epoch.length === 1,
            },
            {
              name: 'NDCG@10',
              x: history.epoch,
              y: history.ndcg,
              colour: t.tab1,
              opacity,
              markers: history.epoch.length === 1,
            },
          ]),
        ],
        {
          figure: fig,
          title: 'Held-out ranking performance',
          x: { label: 'Epoch', limits: [0, epochs] },
          y: { label: 'Ranking quality', limits: [0, 0.6] },
        },
      )
    },
    [history, epochs, stale, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Collaborative Filtering & Recommender Embeddings"
      purpose="Explore latent matrix factorisation, two-tower dual encoders, and ranking evaluation metrics (Recall@10, NDCG@10)."
      playback={playback}
      controls={
        <>
          <Select label="Model architecture" value={model} options={MODELS} onChange={(v) => set({ model: v })} />
          <Select label="Latent factors" value={factors} options={FACTORS} onChange={(v) => set({ factors: v })} />
          <NumberField
            label="Training epochs"
            value={epochs}
            onChange={(v) => set({ epochs: v })}
            min={1}
            max={200}
            step={1}
            integer
            ladder={[15, 30, 60]}
          />
          <div className="w-full">
            <Player controller={playback} stamp={(f) => `epoch ${checkpoints[f]?.epoch ?? 0}`} />
          </div>
        </>
      }
      readouts={[
        { label: 'Epoch', value: current ? current.epoch : '—' },
        { label: 'Recall@10', value: curRecall !== undefined ? formatNumber(Number(curRecall.toFixed(3))) : '—' },
        { label: 'NDCG@10', value: curNdcg !== undefined ? formatNumber(Number(curNdcg.toFixed(3))) : '—' },
        { label: 'Catalogue', value: '60 users, 80 items' },
        ...(stale ? [{ label: 'Training', value: `${Math.round(job.progress * 100)}%` }] : []),
      ]}
      caption={
        'Interactive Recommender Systems (Rendle et al., 2009; Koren et al., 2009). Left: joint 2D PCA projection of user representations (orange dots) and item representations (blue dots). Right: evaluation curves showing Recall@10 and NDCG@10 on held-out user interactions. As Bayesian Personalised Ranking (BPR) optimises pairwise margins, users and their preferred items pull together in latent factor space.'
      }
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={350 / 300} build={buildMap} />
        <ResponsiveChart className="min-w-0" aspect={350 / 300} build={buildMetrics} />
      </div>
    </FigureFrame>
  )
}
