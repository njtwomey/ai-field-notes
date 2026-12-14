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
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import { geodesicArc } from '../_shared/hyperbolic'
import type { TrainingInput, TrainingResult } from './training.stage'

const BURN_IN = 10
const CIRCLE = Array.from({ length: 181 }, (_, k) => (2 * Math.PI * k) / 180)
const DISC_LIMITS: [number, number] = [-1.06, 1.06]
/** The deepest tree offered for each branching factor (at most 121 nodes, so a run stays near two seconds). */
const DEEPEST: Record<number, number> = { 2: 5, 3: 4 }
const fmt = (v: number) => (Number.isFinite(v) ? formatNumber(v, { digits: 3 }) : '—')

/** The last finished result of a job, kept while a new one runs. */
function useLastResult<R>(result: R | undefined): R | undefined {
  const [held, setHeld] = useState<R | undefined>(undefined)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

/** Edges as one polyline with gaps. */
function edgePaths(edges: readonly [number, number][], draw: (a: number, b: number) => { x: number[]; y: number[] }) {
  const x: number[] = []
  const y: number[] = []
  for (const [a, b] of edges) {
    const p = draw(a, b)
    x.push(...p.x, Number.NaN)
    y.push(...p.y, Number.NaN)
  }
  return { x, y }
}

/**
 * Poincaré embeddings of a balanced tree's is-a pairs, trained epoch by epoch in the stage worker: Riemannian SGD in
 * the Poincaré disc against plain SGD with the same loss in the Euclidean plane, scrubbed with a player.
 */
export function PoincareTraining() {
  const t = useTokens()
  const { values, set } = useParams({ branching: 3, depth: 3, epochs: 300, rate: 0.1, negatives: 10, seed: 1 })
  const { branching, epochs, rate, negatives, seed } = values
  const depth = Math.min(values.depth, DEEPEST[branching] ?? 3)

  const stages = useMemo(() => {
    const input: TrainingInput = { branching, depth, epochs, rate, negatives, burnIn: BURN_IN, seed }
    return [
      contentStage<undefined, TrainingResult>({
        name: 'training in the disc and in the plane',
        module: 'hyperbolic-and-non-euclidean-embeddings/training',
        fn: 'trainTree',
        input: () => input,
      }),
    ]
  }, [branching, depth, epochs, rate, negatives, seed])
  const job = useJob<TrainingResult>({ stages, inputs: [branching, depth, epochs, rate, negatives, seed] })
  const result = useLastResult(job.phase === 'done' ? job.result : undefined)
  const stale = job.phase === 'running'

  const frames = result ? result.epochs.length : 1
  const playback = usePlayback(frames, { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [result, pause, seek])
  const k = Math.min(playback.frame, frames - 1)
  const epoch = result ? result.epochs[k] : 0

  // A fixed window for the plane over the whole run, so the motion shows.
  const planeLimits = useMemo((): [number, number] => {
    if (!result) return [-1, 1]
    let m = 1e-3
    for (const frame of result.euclidean.z) for (const p of frame) m = Math.max(m, Math.abs(p[0]), Math.abs(p[1]))
    return [-1.08 * m, 1.08 * m]
  }, [result])

  const nodeLayers = useCallback(
    (z: readonly (readonly number[])[], branch: readonly number[], opacity: number) => {
      const subtree = (b: number) => branch.map((_, v) => v).filter((v) => branch[v] === b)
      return points(
        [
          ...[0, 1, 2].map((b) => ({
            name: `subtree ${b + 1}`,
            x: subtree(b).map((v) => z[v][0]),
            y: subtree(b).map((v) => z[v][1]),
            colour: [t.tab0, t.tab1, t.tab2][b],
            size: 6,
            opacity,
          })),
          { name: 'root', x: [z[0][0]], y: [z[0][1]], colour: t.fg, symbol: 'diamond', size: 11, opacity },
        ].filter((s) => s.x.length > 0),
      )
    },
    [t],
  )

  const buildDisc = useCallback(
    (fig: Figure) => {
      const z = result?.poincare.z[k]
      const arcs = result && z ? edgePaths(result.edges, (a, b) => geodesicArc(z[a], z[b], 16)) : { x: [], y: [] }
      return cartesian(
        [
          lines([
            { name: 'boundary', x: CIRCLE.map(Math.cos), y: CIRCLE.map(Math.sin), colour: t.muted, width: 1 },
            { name: 'tree edge', x: arcs.x, y: arcs.y, colour: t.muted, width: 0.8, opacity: 0.6 },
          ]),
          ...(result && z ? [nodeLayers(z, result.branch, stale ? 0.4 : 1)] : []),
        ],
        {
          figure: fig,
          title: 'Poincaré disc, Riemannian SGD',
          aspect: 'equal',
          legend: false,
          x: { show: false, splitLine: false, limits: DISC_LIMITS },
          y: { show: false, splitLine: false, limits: DISC_LIMITS },
        },
      )
    },
    [result, k, stale, nodeLayers, t],
  )

  const buildPlane = useCallback(
    (fig: Figure) => {
      const z = result?.euclidean.z[k]
      const segs =
        result && z
          ? edgePaths(result.edges, (a, b) => ({ x: [z[a][0], z[b][0]], y: [z[a][1], z[b][1]] }))
          : { x: [], y: [] }
      return cartesian(
        [
          lines([{ name: 'tree edge', x: segs.x, y: segs.y, colour: t.muted, width: 0.8, opacity: 0.6 }]),
          ...(result && z ? [nodeLayers(z, result.branch, stale ? 0.4 : 1)] : []),
        ],
        {
          figure: fig,
          title: 'Euclidean plane, SGD',
          aspect: 'equal',
          legend: false,
          x: { show: false, splitLine: false, limits: planeLimits },
          y: { show: false, splitLine: false, limits: planeLimits },
        },
      )
    },
    [result, k, stale, planeLimits, nodeLayers, t],
  )

  const buildScores = useCallback(
    (fig: Figure) => {
      const x = result ? result.epochs : []
      return cartesian(
        [
          lines([
            { name: 'Poincaré disc', x, y: result ? result.poincare.map : [], colour: t.tab3, width: 2 },
            { name: 'Euclidean plane', x, y: result ? result.euclidean.map : [], colour: t.tab4, width: 2 },
            { name: 'now', x: [epoch, epoch], y: [0, 1], colour: t.muted, dash: 'dashed', width: 1 },
          ]),
        ],
        {
          figure: fig,
          title: 'mean average precision of the reconstruction',
          x: { label: 'epoch', limits: [0, Math.max(1, epochs)] },
          y: { label: 'MAP', limits: [0, 1] },
        },
      )
    },
    [result, epoch, epochs, t],
  )

  const leafNorm = useMemo(() => {
    const z = result?.poincare.z[k]
    if (!result || !z) return Number.NaN
    const deepest = Math.max(...result.depth)
    const leaves = result.depth.map((d, v) => (d === deepest ? v : -1)).filter((v) => v >= 0)
    return leaves.reduce((s, v) => s + Math.hypot(z[v][0], z[v][1]), 0) / leaves.length
  }, [result, k])

  return (
    <FigureFrame
      width="fill"
      height="auto"
      playback={playback}
      title="Learning a hierarchy in the disc and in the plane"
      caption={`Poincaré embeddings of a balanced tree${result ? ` (${result.n} nodes, ${result.pairs} is-a pairs of its transitive closure)` : ''}, trained in the worker. Each pair $(u, v)$, $u$ below $v$, is pulled together against ${negatives} sampled nodes unrelated to $u$ through the softmax loss of Nickel and Kiela. Left: Riemannian SGD in the Poincaré disc, which scales each Euclidean gradient by $(1 - \\|\\theta\\|^2)^2/4$. Right: plain SGD on the same loss with the Euclidean distance. Both start within 0.001 of the origin and run the first ${BURN_IN} epochs at a tenth of the rate. Colours mark the root's subtrees and the ink diamond is the root. Play or scrub the epochs. In the disc the root stays near the centre, the subtrees separate in angle and the leaves move out towards the boundary, so a node's norm records its depth. With the default tree the plane has no such room: the deeper levels overlap, and the mean average precision of ranking each node's ancestors and descendants above the rest by distance ends near 0.69, against about 0.95 in the disc. A small tree, such as branching 2 and depth 3, fits in the plane equally well.${stale ? ` (Training: ${Math.round(100 * job.progress)}%.)` : ''}${job.phase === 'error' ? ` (Training failed: ${String(job.error)}.)` : ''}`}
      controls={
        <>
          <NumberField
            label="branching factor"
            value={branching}
            onChange={(v) => set({ branching: v, depth: Math.min(values.depth, DEEPEST[v] ?? 3) })}
            min={2}
            max={3}
            step={1}
            integer
          />
          <NumberField
            label="depth"
            value={depth}
            onChange={(v) => set({ depth: v })}
            min={1}
            max={DEEPEST[branching] ?? 3}
            step={1}
            integer
          />
          <NumberField
            label="epochs"
            value={epochs}
            onChange={(v) => set({ epochs: v })}
            min={20}
            max={2000}
            step={10}
            integer
            ladder={[100, 300, 1000]}
          />
          <NumberField
            label="learning rate $\eta$"
            value={rate}
            onChange={(v) => set({ rate: v })}
            min={0.001}
            max={3}
            step={0.01}
            ladder={[0.03, 0.1, 0.3, 1]}
          />
          <NumberField
            label="negatives per pair"
            value={negatives}
            onChange={(v) => set({ negatives: v })}
            min={1}
            max={50}
            step={1}
            integer
            ladder={[5, 10, 20]}
          />
          <NumberField
            label="seed"
            value={seed}
            onChange={(v) => set({ seed: v })}
            min={0}
            max={999}
            step={1}
            integer
          />
          <div className="w-full">
            <Player controller={playback} stamp={() => `epoch ${epoch}`} />
          </div>
        </>
      }
      readouts={[
        { label: 'epoch', value: String(epoch) },
        { label: 'MAP, disc', value: fmt(result ? result.poincare.map[k] : Number.NaN) },
        { label: 'MAP, plane', value: fmt(result ? result.euclidean.map[k] : Number.NaN) },
        { label: 'mean rank, disc', value: fmt(result ? result.poincare.meanRank[k] : Number.NaN) },
        { label: 'mean rank, plane', value: fmt(result ? result.euclidean.meanRank[k] : Number.NaN) },
        { label: 'mean $\\|z\\|$ of the deepest nodes, disc', value: fmt(leafNorm) },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" square build={buildDisc} />
        <ResponsiveChart className="min-w-0" square build={buildPlane} />
      </div>
      <ResponsiveChart aspect={720 / 240} narrowAspect={1.4} build={buildScores} />
    </FigureFrame>
  )
}
