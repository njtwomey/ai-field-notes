/**
 * Showcase: semi-supervised node classification on Zachary's karate club with a two-layer GCN, GAT or GraphSAGE,
 * composed from omai-engine/nn's graph layers and trained by Adam in the worker (gnn-study.ts, gnn.worker.ts). The page
 * draws the run's checkpoints: predicted clubs on the graph (laid out by omai-render's `forceLayout`), GAT attention on
 * the edges, the 2-D logits and the curves.
 */
import { useCallback, useEffect, useMemo, useState } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import { extentOf, type Figure } from 'omai-render/figure'
import { forceLayout } from 'omai-render/layout'
import { workerStage } from 'omai-render/producer'
import {
  ControlPanel,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  Select,
  useJob,
  usePlayback,
  useParams,
  useTokens,
} from 'omai-render/react'
import { useHeldRange } from '@lab/kit/plot/data'
import { formatValue } from '@lab/views/format'
import { type GnnInput, type GnnKind, type GnnRun, karate, type SageAggregate } from './gnn-study'

const f3 = (v: number | undefined) =>
  v !== undefined && Number.isFinite(v) ? formatValue(Number(v.toPrecision(3))) : '—'
const CLUBS = ['Mr. Hi', 'Officer']
const KINDS: { value: GnnKind; label: string }[] = [
  { value: 'gcn', label: 'graph convolution (GCN)' },
  { value: 'gat', label: 'graph attention (GAT)' },
  { value: 'sage', label: 'GraphSAGE' },
]
const AGGREGATES: SageAggregate[] = ['mean', 'max', 'pool', 'sum']
const LAYER_NAMES: Record<GnnKind, string> = { gcn: 'gcnConv', gat: 'gatConv', sage: 'sageConv' }
const DEFAULTS = {
  kind: 'gat' as GnnKind,
  hidden: 8,
  heads: 2,
  aggregate: 'mean' as SageAggregate,
  perClass: 1,
  steps: 200,
  stepSize: 0.02,
  seed: 1,
}

/** The value, once it has stopped changing for `ms`: training starts when a control settles. */
function useSettled<T>(value: T, ms = 300): T {
  const [settled, setSettled] = useState(value)
  useEffect(() => {
    const id = setTimeout(() => setSettled(value), ms)
    return () => clearTimeout(id)
  }, [value, ms])
  return settled
}

/** Points [x, y] joined in pairs, as one line series with gaps. */
const segmentLine = (segs: readonly (readonly [readonly [number, number], readonly [number, number]])[]) => ({
  x: segs.flatMap(([a, b]) => [a[0], b[0], Number.NaN]),
  y: segs.flatMap(([a, b]) => [a[1], b[1], Number.NaN]),
})

export function NodeClassificationShowcase() {
  const tk = useTokens()
  const { values: v, set } = useParams(DEFAULTS)
  const data = useMemo(() => karate(), [])
  const clubs = data.labels
  // Labelled members: the leaders first (0 is Mr. Hi, 33 the Officer), then the next members of each club by index.
  const train = useMemo(() => {
    const a = clubs.flatMap((c, i) => (c === 0 ? [i] : [])).slice(0, v.perClass)
    const b = clubs
      .flatMap((c, i) => (c === 1 ? [i] : []))
      .reverse()
      .slice(0, v.perClass)
    return [...a, ...b]
  }, [clubs, v.perClass])
  const input = useMemo<GnnInput>(
    () => ({
      kind: v.kind,
      hidden: v.hidden,
      heads: v.heads,
      aggregate: v.aggregate,
      train,
      steps: v.steps,
      stepSize: v.stepSize,
      seed: v.seed,
    }),
    [v.kind, v.hidden, v.heads, v.aggregate, train, v.steps, v.stepSize, v.seed],
  )
  const settled = useSettled(input)
  const stages = useMemo(
    () => [
      workerStage<unknown, GnnRun>({
        name: 'training the graph network',
        createWorker: () => new Worker(new URL('./gnn.worker.ts', import.meta.url), { type: 'module' }),
        input: (): GnnInput => settled,
      }),
    ],
    [settled],
  )
  const job = useJob<GnnRun>({ stages, inputs: [settled] })
  const [held, setHeld] = useState<GnnRun | undefined>(undefined)
  const fresh = job.phase === 'done' ? job.result : undefined
  if (fresh !== undefined && fresh !== held) setHeld(fresh)
  const run = fresh ?? held
  const stale = job.phase === 'running' || settled !== input
  const opacity = stale ? 0.5 : 1
  const shots = run?.checkpoints ?? []
  const playback = usePlayback(Math.max(1, shots.length), { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [run, pause, seek])
  const index = Math.min(playback.frame, Math.max(0, shots.length - 1))
  const shot = shots[index]
  const shown = run?.input ?? input

  const pos = useMemo(() => {
    const layout = forceLayout(
      {
        nodes: clubs.map((_, i) => ({ id: String(i), width: 10, height: 10 })),
        edges: data.pairs.map(([a, b]) => ({ from: String(a), to: String(b) })),
      },
      { seed: 1, maxIter: 400 },
    )
    return clubs.map((_, i) => {
      const box = layout.nodes[String(i)]
      return { x: box?.x ?? 0, y: -(box?.y ?? 0) }
    })
  }, [clubs, data])
  const predicted = shot ? shot.logits.map((r) => (r[1] > r[0] ? 1 : 0)) : null

  // GAT: each friendship's attention, the mean of its two directions, against the uniform share 1/(degree + 1).
  const edgeBins = useMemo(() => {
    const plain = data.pairs.map(([a, b]) => [[pos[a].x, pos[a].y] as const, [pos[b].x, pos[b].y] as const] as const)
    const attention = shot?.attention
    const edges = run?.edges
    if (!attention || !edges) return { plain, low: [], high: [] }
    const deg = new Array<number>(clubs.length).fill(1)
    edges.target.forEach((t, k) => {
      if (edges.source[k] !== t) deg[t]++
    })
    const ratio = new Map<string, number[]>()
    edges.source.forEach((u, k) => {
      const t = edges.target[k]
      if (u === t) return
      const key = `${Math.min(u, t)}-${Math.max(u, t)}`
      ratio.set(key, [...(ratio.get(key) ?? []), attention[k] * deg[t]])
    })
    const low: typeof plain = []
    const high: typeof plain = []
    const mid: typeof plain = []
    data.pairs.forEach(([a, b], k) => {
      const r = ratio.get(`${Math.min(a, b)}-${Math.max(a, b)}`) ?? [1]
      const m = r.reduce((s, x) => s + x, 0) / r.length
      ;(m > 1.25 ? high : m < 0.8 ? low : mid).push(plain[k])
    })
    return { plain: mid, low, high }
  }, [data, pos, shot, run, clubs])

  const h = run?.history
  const hi = h && shot ? h.step.indexOf(shot.step) : -1
  const runKey = JSON.stringify(shown)
  const logitRange = useHeldRange(extentOf(shot ? shot.logits.flat() : [-1, 1]) ?? [-1, 1], runKey)
  const lossRange = useHeldRange(extentOf(h ? [0, ...h.loss.filter(Number.isFinite)] : [0, 1]) ?? [0, 1], runKey)
  const empty = !run ? 'training…' : undefined

  const buildGraph = useCallback(
    (fig: Figure) => {
      const sel = (ids: readonly number[]) => ({ x: ids.map((i) => pos[i].x), y: ids.map((i) => pos[i].y) })
      const all = clubs.map((_, i) => i)
      const wrong = predicted ? all.filter((i) => predicted[i] !== clubs[i]) : []
      const members = predicted
        ? [0, 1].map((c) => ({
            name: `predicted ${CLUBS[c]}`,
            ...sel(all.filter((i) => predicted[i] === c)),
            colour: c === 0 ? tk.tab0 : tk.tab1,
            symbol: c === 0 ? 'circle' : 'rect',
            size: 10,
            opacity,
          }))
        : [0, 1].map((c) => ({
            name: `joined ${CLUBS[c]}`,
            ...sel(all.filter((i) => clubs[i] === c)),
            colour: tk.muted,
            symbol: c === 0 ? 'circle' : 'rect',
            size: 10,
          }))
      return cartesian(
        [
          lines([
            { name: 'friendships', ...segmentLine(edgeBins.plain), colour: tk.muted, width: 1 },
            ...(edgeBins.low.length > 0
              ? [
                  {
                    name: 'less attention',
                    ...segmentLine(edgeBins.low),
                    colour: tk.muted,
                    width: 1,
                    dash: 'dashed' as const,
                  },
                ]
              : []),
            ...(edgeBins.high.length > 0
              ? [{ name: 'more attention', ...segmentLine(edgeBins.high), colour: tk.fg, width: 2.5 }]
              : []),
          ]),
          points([
            { name: 'labelled', ...sel(shown.train), colour: tk.fg, size: 18, opacity: 0.9 },
            ...(wrong.length > 0 ? [{ name: 'wrong club', ...sel(wrong), colour: tk.tab7, size: 17 }] : []),
            ...members,
          ]),
        ],
        {
          figure: fig,
          title: empty ?? 'the club predicted for every member',
          legend: true,
          aspect: 'equal',
          x: { label: 'layout x' },
          y: { label: 'layout y' },
        },
      )
    },
    [pos, clubs, predicted, edgeBins, shown, empty, opacity, tk],
  )
  const buildLogits = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points(
            shot
              ? [
                  ...[0, 1].map((c) => {
                    const ids = clubs.flatMap((club, i) => (club === c ? [i] : []))
                    return {
                      name: `joined ${CLUBS[c]}`,
                      x: ids.map((i) => shot.logits[i][0]),
                      y: ids.map((i) => shot.logits[i][1]),
                      colour: c === 0 ? tk.tab0 : tk.tab1,
                      symbol: c === 0 ? 'circle' : 'rect',
                      size: 9,
                      opacity,
                    }
                  }),
                  {
                    name: 'labelled',
                    x: shown.train.map((i) => shot.logits[i][0]),
                    y: shown.train.map((i) => shot.logits[i][1]),
                    colour: tk.fg,
                    symbol: 'diamond',
                    size: 13,
                  },
                ]
              : [{ name: 'members', x: [Number.NaN], y: [Number.NaN], colour: tk.muted }],
          ),
        ],
        {
          figure: fig,
          title: empty ?? 'the two logits of every member',
          legend: true,
          x: { label: 'logit: Mr. Hi', limits: logitRange },
          y: { label: 'logit: Officer', limits: logitRange },
        },
      ),
    [shot, clubs, shown, logitRange, empty, opacity, tk],
  )
  const buildAccuracy = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            ...(h
              ? [
                  { name: 'accuracy (labelled)', x: h.step, y: h.trainAccuracy, colour: tk.tab2, opacity },
                  { name: 'accuracy (unlabelled)', x: h.step, y: h.testAccuracy, colour: tk.tab3, opacity },
                ]
              : []),
            ...(shot
              ? [
                  {
                    name: 'checkpoint',
                    x: [shot.step, shot.step],
                    y: [0, 1.02],
                    colour: tk.fg,
                    dash: 'dashed' as const,
                    width: 1,
                  },
                ]
              : []),
          ]),
        ],
        {
          figure: fig,
          title: 'accuracy',
          legend: true,
          x: { label: 'step', limits: [0, shown.steps] },
          y: { label: 'accuracy', limits: [0, 1.02] },
        },
      ),
    [h, shot, shown, opacity, tk],
  )
  const buildLoss = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(h ? [{ name: 'loss (labelled)', x: h.step, y: h.loss, colour: tk.tab4, opacity }] : []),
          points(
            shot && h && hi >= 0
              ? [{ name: 'checkpoint', x: [shot.step], y: [h.loss[hi]], colour: tk.fg, size: 9 }]
              : [],
          ),
        ],
        {
          figure: fig,
          title: 'loss',
          x: { label: 'step', limits: [0, shown.steps] },
          y: { label: 'loss (labelled)', limits: lossRange },
        },
      ),
    [h, hi, shot, shown, lossRange, opacity, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Graph neural networks: semi-supervised node classification"
      purpose="Two rounds of message passing carry a handful of labels across the friendship graph: after training on one member per club, the network places most members in the club they joined."
      controls={
        <div className="flex w-full flex-col gap-2">
          <ControlPanel title="1 · first layer" columns={3}>
            <Select label="layer" value={v.kind} options={KINDS} onChange={(c) => set({ kind: c })} />
            <NumberField
              label="hidden width"
              value={v.hidden}
              onChange={(c) => set({ hidden: c })}
              min={1}
              max={64}
              integer
              ladder={[4, 8, 16]}
            />
            {v.kind === 'gat' && (
              <NumberField
                label="heads"
                value={v.heads}
                onChange={(c) => set({ heads: c })}
                min={1}
                max={8}
                integer
                ladder={[1, 2, 4]}
              />
            )}
            {v.kind === 'sage' && (
              <Select
                label="aggregator"
                value={v.aggregate}
                options={AGGREGATES.map((a) => ({ value: a, label: a }))}
                onChange={(c) => set({ aggregate: c })}
              />
            )}
          </ControlPanel>
          <ControlPanel title="2 · labels" columns={1}>
            <NumberField
              label="labelled members per club"
              value={v.perClass}
              onChange={(c) => set({ perClass: c })}
              min={1}
              max={10}
              integer
              ladder={[1, 2, 4]}
            />
          </ControlPanel>
          <ControlPanel title="3 · training (Adam, full batch)" columns={3}>
            <NumberField
              label="steps"
              value={v.steps}
              onChange={(c) => set({ steps: c })}
              min={1}
              max={2000}
              integer
              ladder={[100, 200, 500]}
            />
            <NumberField
              label="learning rate"
              value={v.stepSize}
              onChange={(c) => set({ stepSize: c })}
              min={0.0001}
              max={1}
              log
              ladder={[0.005, 0.02, 0.05]}
            />
            <NumberField label="seed" value={v.seed} onChange={(c) => set({ seed: c })} min={0} max={9999} integer />
          </ControlPanel>
          <Player controller={playback} stamp={(i) => `checkpoint: step ${shots[i]?.step ?? 0}`} />
        </div>
      }
      playback={playback}
      readouts={[
        { label: 'step', value: shot ? shot.step : '—' },
        { label: 'loss (labelled)', value: h && hi >= 0 ? f3(h.loss[hi]) : '—' },
        { label: 'accuracy (labelled)', value: h && hi >= 0 ? f3(h.trainAccuracy[hi]) : '—' },
        { label: 'accuracy (unlabelled)', value: h && hi >= 0 ? f3(h.testAccuracy[hi]) : '—' },
        { label: 'labelled members', value: shown.train.join(', ') },
      ]}
      caption={
        <>
          omai-engine <code>karateClub</code> (34 members, 78 friendships, one identity feature per member) and a{' '}
          <code>{LAYER_NAMES[shown.kind]}</code> layer of width {shown.hidden}
          {shown.kind === 'gat' ? ` × ${shown.heads} heads` : ''} with tanh, then a layer of the same kind to two
          logits, trained by Adam on the cross-entropy of the labelled members only (large dark marks). Top left: the
          friendship graph, each member coloured and shaped by the predicted club, with a red halo where it is not the
          club they joined.{' '}
          {shown.kind === 'gat'
            ? 'Edges: thick where the first layer attends to a friend more than the uniform share 1/(degree + 1), dashed where less (averaged over heads and both directions). '
            : ''}
          Top right: every member&apos;s two logits, a 2-D embedding in which the clubs separate. Below: accuracy on the
          labelled and unlabelled members, and the loss. Training runs when a setting changes; play the checkpoints from
          step 0.
        </>
      }
    >
      <div className="grid w-full gap-2 md:grid-cols-2">
        <ResponsiveChart aspect={1.1} build={buildGraph} />
        <ResponsiveChart aspect={1.1} build={buildLogits} />
        <ResponsiveChart aspect={1.65} build={buildAccuracy} />
        <ResponsiveChart aspect={1.65} build={buildLoss} />
      </div>
    </FigureFrame>
  )
}
