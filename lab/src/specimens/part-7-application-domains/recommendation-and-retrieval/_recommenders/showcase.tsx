/**
 * Showcase: recommenders from popularity to two towers. One recommender (./recsys.ts, composed from omai-engine calls)
 * is trained in the worker on implicit feedback (a clustered low-rank taste model under popularity-biased exposure, the
 * last items of each user held out); the page draws every checkpoint: every user's scores, held-out recall and NDCG
 * against the epoch, the embedding map, and the chosen user's top-k list.
 */
import { useCallback, useEffect, useMemo, useState } from 'react'
import { cartesian, heatmap, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  usePlayback,
  useParams,
  useTokens,
  Select,
} from 'omai-render/react'
import { slot } from '@lab/kit/plot/data'
import { formatValue } from '@lab/views/format'
import {
  implicitFeedback,
  RECOMMENDERS,
  topK,
  type RecommenderInput,
  type RecommenderKind,
  type RecommenderRun,
} from './recsys'
import { TrainBar, useTrainedRun } from './train'

const f3 = (v: number | undefined) =>
  v !== undefined && Number.isFinite(v) ? formatValue(Number(v.toPrecision(3))) : '—'
const CATEGORIES = ['category 1', 'category 2', 'category 3', 'category 4', 'category 5']

export function RecommenderShowcase() {
  const t = useTokens()
  const { values, set } = useParams({
    users: 80,
    items: 100,
    exposureBias: 1,
    stickiness: 1.5,
    dataSeed: 1,
    kind: 'bpr' as RecommenderKind,
    dimension: 16,
    neighbours: 20,
    epochs: 15,
    stepSize: 0.01,
    regularisation: 0.01,
    k: 10,
    seed: 1,
  })
  const v = values
  const settings: RecommenderInput = {
    knobs: { users: v.users, items: v.items, exposureBias: v.exposureBias, stickiness: v.stickiness },
    dataSeed: v.dataSeed,
    model: v.kind,
    dimension: v.dimension,
    neighbours: v.neighbours,
    epochs: v.epochs,
    stepSize: v.stepSize,
    regularisation: v.regularisation,
    k: v.k,
    seed: v.seed,
  }
  const trained = useTrainedRun<RecommenderInput, RecommenderRun>(
    settings,
    (s) => ({ task: 'run', input: s }),
    'training',
  )
  const snap = trained.shown?.result ?? null
  const shown = trained.shown?.settings ?? settings

  // The data of the run shown (the same generator the worker runs).
  const knobsKey = JSON.stringify(shown.knobs)
  const data = useMemo(
    () => implicitFeedback(shown.dataSeed, JSON.parse(knobsKey) as RecommenderInput['knobs']),
    [knobsKey, shown.dataSeed],
  )
  const U = data.users
  const I = data.items

  // The checkpoint shown: a new run opens at epoch 0.
  const shots = useMemo(() => snap?.checkpoints ?? [], [snap])
  const count = Math.max(1, shots.length)
  const playback = usePlayback(count, { fps: 4 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [snap, pause, seek])
  const index = Math.min(playback.frame, count - 1)
  const shot = shots[index]

  // The chosen user: drag the line on the score matrix.
  const [chosen, setChosen] = useState(0)
  const user = Math.min(chosen, U - 1)

  // Scores as a users × items field, each row scaled to [0, 1] so every user's ranking shows.
  const field = useMemo(() => {
    if (!shot) return null
    return Array.from({ length: U }, (_, u) => {
      const row = shot.scores.slice(u * I, (u + 1) * I)
      const lo = Math.min(...row)
      const hi = Math.max(...row)
      return row.map((s) => (hi > lo ? (s - lo) / (hi - lo) : 0.5))
    })
  }, [shot, U, I])

  const k = shown.k
  const list = useMemo(
    () => (shot ? topK(shot.scores.slice(user * I, (user + 1) * I), k, data.seen[user] ?? new Set()) : []),
    [shot, user, I, k, data],
  )
  const heldOut = data.held[user] ?? new Set<number>()
  const hits = list.filter((i) => heldOut.has(i))
  const h = snap?.history
  const hi = h && shot ? h.epoch.indexOf(shot.epoch) : -1
  const name = RECOMMENDERS.find((r) => r.kind === shown.model)?.name ?? shown.model
  const empty = !snap ? (trained.running ? 'training…' : 'press Train to start') : undefined

  const buildScores = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          ...(field
            ? [
                heatmap(field, {
                  x: Array.from({ length: I }, (_, i) => i),
                  y: Array.from({ length: U }, (_, u) => u),
                  smooth: 'cells',
                  ramp: 'blues',
                  range: [0, 1],
                  opacity: 0.8,
                  label: 'score (row-scaled)',
                }),
              ]
            : []),
          points([
            {
              name: 'training interactions',
              x: data.train.map(([, i]) => i),
              y: data.train.map(([u]) => u),
              colour: t.muted,
              size: 3,
            },
            {
              name: 'held-out items',
              x: data.test.map(([, i]) => i),
              y: data.test.map(([u]) => u),
              colour: t.tab1,
              size: 6,
              symbol: 'emptyCircle',
            },
          ]),
        ],
        {
          figure: fig,
          title: empty ?? `${name}: every user's scores`,
          x: { label: 'item', limits: [-0.5, I - 0.5] },
          y: { label: 'user', limits: [-0.5, U - 0.5] },
        },
      ),
    [field, data, I, U, t, empty, name],
  )
  const buildMetrics = useCallback(
    (fig: Figure) =>
      cartesian(
        h
          ? [
              lines([
                { name: `recall@${k}`, x: h.epoch, y: h.recall, colour: t.tab0 },
                { name: `NDCG@${k}`, x: h.epoch, y: h.ndcg, colour: t.tab1 },
              ]),
              ...(h.epoch.length === 1
                ? [points([{ name: 'untrained model', x: h.epoch, y: h.recall, colour: t.tab0, size: 10 }])]
                : []),
            ]
          : [],
        {
          figure: fig,
          title: empty ?? 'held-out ranking quality',
          x: { label: 'epoch', limits: [0, Math.max(1, shown.epochs)] },
          y: { label: `held-out metric @${k}`, limits: [0, 1.02] },
        },
      ),
    [h, k, t, empty, shown.epochs],
  )
  const buildMap = useCallback(
    (fig: Figure) => {
      const layers = []
      if (shot?.userMap) {
        const m = shot.userMap
        layers.push(
          points([
            {
              name: 'users',
              x: Array.from({ length: U }, (_, u) => m[u * 2] ?? 0),
              y: Array.from({ length: U }, (_, u) => m[u * 2 + 1] ?? 0),
              colour: t.muted,
              size: 4,
              opacity: 0.5,
            },
          ]),
        )
      }
      if (shot?.itemMap) {
        const m = shot.itemMap
        layers.push(
          points(
            CATEGORIES.map((c, g) => {
              const items = data.category.flatMap((cat, i) => (cat === g ? [i] : []))
              return {
                name: c,
                x: items.map((i) => m[i * 2] ?? 0),
                y: items.map((i) => m[i * 2 + 1] ?? 0),
                colour: slot(t, g),
              }
            }),
          ),
        )
      }
      if (shot?.userMap) {
        const m = shot.userMap
        layers.push(
          points([
            {
              name: `user ${user}`,
              x: [m[user * 2] ?? 0],
              y: [m[user * 2 + 1] ?? 0],
              colour: t.fg,
              size: 12,
              symbol: 'diamond',
            },
          ]),
        )
      }
      return cartesian(layers, {
        figure: fig,
        title: empty ?? (shot?.itemMap ? 'learned embeddings' : 'no learned embeddings'),
        x: { label: 'principal axis 1' },
        y: { label: 'principal axis 2' },
      })
    },
    [shot, U, data, t, user, empty],
  )
  const buildList = useCallback(
    (fig: Figure) => {
      const pref = data.preference[user] ?? []
      return cartesian(
        [
          ...(list.length > 0
            ? [
                points(
                  CATEGORIES.map((c, g) => {
                    const ranks = list.flatMap((i, r) => (data.category[i] === g ? [r] : []))
                    return {
                      name: c,
                      x: ranks.map((r) => r + 1),
                      y: ranks.map((r) => pref[list[r] ?? 0] ?? 0),
                      colour: slot(t, g),
                      labels: ranks.map((r) => `item ${list[r]}`),
                      labelPosition: 'top' as const,
                    }
                  }),
                ),
              ]
            : []),
          ...(hits.length > 0
            ? [
                points([
                  {
                    name: 'held-out (a hit)',
                    x: hits.map((i) => list.indexOf(i) + 1),
                    y: hits.map((i) => pref[i] ?? 0),
                    colour: t.fg,
                    size: 16,
                    symbol: 'emptyCircle',
                  },
                ]),
              ]
            : []),
        ],
        {
          figure: fig,
          title: empty ?? `user ${user}: top ${k} unseen items`,
          x: { label: 'rank', limits: [0.5, k + 0.5] },
          y: { label: 'true affinity wᵤᵀvᵢ' },
        },
      )
    },
    [data, user, list, hits, t, empty, k],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Recommenders: from popularity to two towers"
      purpose="Every recommender ranks the items a user has not seen; held-out recall and NDCG measure how many of each user's next items land in the top k. Popularity ignores taste; the trained models recover the low-rank structure that exposure bias hides."
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap items-end gap-3">
            <span className="text-xs text-muted-foreground">1 · data</span>
            <NumberField
              label="users"
              value={v.users}
              onChange={(x) => set({ users: x })}
              min={10}
              max={300}
              step={1}
              integer
              ladder={[40, 80, 150]}
            />
            <NumberField
              label="items"
              value={v.items}
              onChange={(x) => set({ items: x })}
              min={10}
              max={300}
              step={1}
              integer
              ladder={[60, 100, 200]}
            />
            <NumberField
              label="exposure bias (Zipf exponent)"
              value={v.exposureBias}
              onChange={(x) => set({ exposureBias: x })}
              min={0}
              max={3}
              step={0.1}
              ladder={[0, 1, 2]}
            />
            <NumberField
              label="category stickiness γ"
              value={v.stickiness}
              onChange={(x) => set({ stickiness: x })}
              min={0}
              max={5}
              step={0.1}
              ladder={[0, 1.5, 3]}
            />
            <NumberField
              label="data seed"
              value={v.dataSeed}
              onChange={(x) => set({ dataSeed: x })}
              min={0}
              max={9999}
              step={1}
              integer
            />
          </div>
          <div className="flex flex-wrap items-end gap-3">
            <span className="text-xs text-muted-foreground">2 · model</span>
            <Select
              label="recommender"
              value={v.kind}
              options={RECOMMENDERS.map((r) => ({ value: r.kind, label: r.name }))}
              onChange={(x) => set({ kind: x })}
            />
            <NumberField
              label="embedding dimension"
              value={v.dimension}
              onChange={(x) => set({ dimension: x })}
              min={1}
              max={64}
              step={1}
              integer
              ladder={[4, 8, 16, 32]}
            />
            <NumberField
              label="neighbours (kNN models)"
              value={v.neighbours}
              onChange={(x) => set({ neighbours: x })}
              min={1}
              max={100}
              step={1}
              integer
              ladder={[5, 20, 50]}
            />
          </div>
          <div className="flex flex-wrap items-end gap-3">
            <span className="text-xs text-muted-foreground">3 · training</span>
            <NumberField
              label="epochs"
              value={v.epochs}
              onChange={(x) => set({ epochs: x })}
              min={1}
              max={200}
              step={1}
              integer
              ladder={[5, 15, 30]}
            />
            <NumberField
              label="learning rate (Adam)"
              value={v.stepSize}
              onChange={(x) => set({ stepSize: x })}
              min={0.0001}
              max={1}
              step={0.001}
              ladder={[0.003, 0.01, 0.03]}
            />
            <NumberField
              label="L2 penalty"
              value={v.regularisation}
              onChange={(x) => set({ regularisation: x })}
              min={0}
              max={1}
              step={0.001}
              ladder={[0.001, 0.01, 0.1]}
            />
            <NumberField
              label="cut-off k"
              value={v.k}
              onChange={(x) => set({ k: x })}
              min={1}
              max={50}
              step={1}
              integer
              ladder={[5, 10, 20]}
            />
            <NumberField
              label="seed"
              value={v.seed}
              onChange={(x) => set({ seed: x })}
              min={0}
              max={9999}
              step={1}
              integer
            />
          </div>
          <TrainBar
            run={trained}
            status={
              snap ? `${snap.history.epoch.length - 1} epochs trained` : trained.running ? 'training' : 'not trained'
            }
          />
          {shots.length > 0 && <Player controller={playback} stamp={(i) => `epoch ${shots[i]?.epoch ?? 0}`} />}
        </div>
      }
      playback={playback}
      readouts={[
        { label: 'epoch', value: shot ? shot.epoch : '—' },
        { label: `recall@${k}`, value: h && hi >= 0 ? f3(h.recall[hi]) : '—' },
        { label: `NDCG@${k}`, value: h && hi >= 0 ? f3(h.ndcg[hi]) : '—' },
        { label: 'hit rate', value: h && hi >= 0 ? f3(h.hitRate[hi]) : '—' },
        { label: 'catalogue coverage', value: h && hi >= 0 ? f3(h.coverage[hi]) : '—' },
        { label: 'training loss', value: h && hi >= 0 ? f3(h.loss[hi]) : '—' },
        { label: 'user', value: user },
        { label: 'seen / held out', value: `${data.seen[user]?.size ?? 0} / ${heldOut.size}` },
        { label: `top ${k}`, value: list.map((i) => (heldOut.has(i) ? `${i}✓` : String(i))).join(' ') || '—' },
        { label: 'hits', value: shot ? `${hits.length} of ${heldOut.size}` : '—' },
      ]}
      caption={`The run (composed from omai-engine calls: losses.bpr, NeuralCF and TwoTower blocks, Adam with the gradient norm clipped at 10, recallAtK, ndcgScore, hitRate and catalogCoverage) trains ${name} on implicit feedback (${U} users, ${I} items; a rank-3 taste model with item categories and user groups; exposure ∝ rank^−${shown.knobs.exposureBias}; each user's last two items held out). Top left: every user's scores at the checkpoint, each row scaled to its own range (dark: ranked high), with the training interactions (small dots) and the held-out items (rings); drag the horizontal line to choose a user. Top right: recall@${k} and NDCG@${k} on the held-out items against the epoch (popularity and the kNN models have nothing to train: one point); drag the epoch line or play the checkpoints from epoch 0. Bottom left: items (and users, pale) on the first two principal axes of the learned embeddings, coloured by item category: categories separate as the taste structure is learned. Bottom right: the chosen user's top ${k} unseen items by rank, at their true affinity, held-out items ringed.`}
    >
      <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
        <ResponsiveChart
          aspect={720 / 420}
          build={buildScores}
          overlay={
            <DraggableLine
              axis="y"
              value={user}
              onChange={(y) => setChosen(Math.max(0, Math.min(U - 1, Math.round(y))))}
              min={0}
              max={U - 1}
              step={1}
              label={`user ${user}`}
            />
          }
        />
        <ResponsiveChart
          aspect={720 / 420}
          build={buildMetrics}
          overlay={
            shot && shots.length > 1 ? (
              <DraggableLine
                axis="x"
                value={shot.epoch}
                onChange={(e) => {
                  pause()
                  seek(nearest(shots, e))
                }}
                min={0}
                max={shots[shots.length - 1]?.epoch ?? 1}
                step={1}
                label={`epoch ${shot.epoch}`}
              />
            ) : undefined
          }
        />
        <ResponsiveChart aspect={720 / 420} build={buildMap} />
        <ResponsiveChart aspect={720 / 420} build={buildList} />
      </div>
    </FigureFrame>
  )
}

/** The index of the checkpoint whose epoch is nearest `epoch`. */
function nearest(shots: readonly { epoch: number }[], epoch: number): number {
  let best = 0
  shots.forEach((c, i) => {
    if (Math.abs(c.epoch - epoch) < Math.abs((shots[best]?.epoch ?? 0) - epoch)) best = i
  })
  return best
}
