import { useCallback, useEffect, useMemo, useState } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  useJob,
  useParams,
  usePlayback,
  useTokens,
  Choice,
} from 'omai-render/react'
import { formatNumber, type Tokens } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import type { DeepWalkInput, DeepWalkResult } from '../_shared/deepwalk.stage'
import { hubsAndLeaves, ROLE_NAMES } from '../_shared/graphs'
import { chanceAgreement, hubsAndLeavesLayout, neighbourAgreement, principalPlane, walkTrace } from '../_shared/walks'

const G = hubsAndLeaves()
const LAYOUT = hubsAndLeavesLayout()
const ROLE = G.role ?? []
const NEIGHBOURS = Array.from({ length: G.n }, () => new Set<number>())
for (const [a, b] of G.edges) {
  NEIGHBOURS[a].add(b)
  NEIGHBOURS[b].add(a)
}
const ROLE_CHANCE = chanceAgreement(ROLE)
/** Animation frames per step of the walk: four steps a second at 60 frames a second. */
const FRAMES_PER_STEP = 15
const DIMENSION = 8
const NEGATIVES = 5

type ColourBy = 'community' | 'role'
const COLOUR_BY: { value: ColourBy; label: string }[] = [
  { value: 'community', label: 'community' },
  { value: 'role', label: 'role' },
]

/** Colour classes of the nodes: the two communities, or the roles (bridges drawn faint). */
function classes(by: ColourBy, t: Tokens): { name: string; colour: string; members: number[] }[] {
  const all = Array.from({ length: G.n }, (_, i) => i)
  if (by === 'community')
    return [0, 1].map((c) => ({
      name: `community ${c + 1}`,
      colour: c === 0 ? t.tab0 : t.tab1,
      members: all.filter((i) => G.community[i] === c),
    }))
  const colours = [t.tab2, t.tab3, t.tab4, t.muted]
  return ROLE_NAMES.map((name, r) => ({ name, colour: colours[r], members: all.filter((i) => ROLE[i] === r) }))
}

/** The node drawn nearest a point. */
function nearestNode(p: readonly [number, number]): number {
  let best = 0
  let bestDistance = Infinity
  LAYOUT.forEach(([x, y], i) => {
    const d = (x - p[0]) ** 2 + (y - p[1]) ** 2
    if (d < bestDistance) {
      bestDistance = d
      best = i
    }
  })
  return best
}

/** The last finished result of a job, kept while a new one runs. */
function useLastResult<R>(result: R | undefined, initial: R | undefined): R | undefined {
  const [held, setHeld] = useState(initial)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

/**
 * node2vec on a graph with two communities and planted roles: a walk-through of one biased walk with the probability
 * of every possible next step, and the skip-gram embedding of many such walks, projected to two dimensions.
 */
export function WalkEmbedding() {
  const t = useTokens()
  const { values, set } = useParams({
    p: 1,
    q: 1,
    walksPerNode: 10,
    length: 40,
    window: 4,
    epochs: 2,
    seed: 1,
    start: 9,
    colourBy: 'community' as ColourBy,
  })
  const { p, q, walksPerNode, length, epochs, seed, start, colourBy } = values
  const contextWindow = values.window

  const trace = useMemo(() => walkTrace(G.n, G.edges, start, length, p, q, seed), [start, length, p, q, seed])
  const steps = trace.steps.length
  const playback = usePlayback(steps * FRAMES_PER_STEP + 1, { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [trace, pause, seek])
  const k = Math.min(Math.floor(playback.frame / FRAMES_PER_STEP), steps)
  const fraction = k < steps ? (playback.frame % FRAMES_PER_STEP) / FRAMES_PER_STEP : 0
  const here = trace.nodes[k]
  const next = trace.nodes[Math.min(k + 1, steps)]
  const walker = useMemo(
    (): [number, number] => [
      LAYOUT[here][0] + fraction * (LAYOUT[next][0] - LAYOUT[here][0]),
      LAYOUT[here][1] + fraction * (LAYOUT[next][1] - LAYOUT[here][1]),
    ],
    [here, next, fraction],
  )
  const step = k < steps ? trace.steps[k] : undefined

  // The next step's probability split by distance from the previous node: back to it, to one of its neighbours, outward.
  const split = useMemo(() => {
    if (!step || k === 0) return undefined
    const previous = trace.nodes[k - 1]
    const shares = [0, 0, 0]
    step.candidates.forEach((c, i) => {
      const kind = c === previous ? 0 : NEIGHBOURS[previous].has(c) ? 1 : 2
      shares[kind] += step.probabilities[i]
    })
    return shares
  }, [step, k, trace])

  const stages = useMemo(() => {
    const input: DeepWalkInput = {
      n: G.n,
      edges: G.edges,
      p,
      q,
      walksPerNode,
      length,
      window: contextWindow,
      dimension: DIMENSION,
      negatives: NEGATIVES,
      epochs,
      seed,
    }
    return [
      contentStage<undefined, DeepWalkResult>({
        name: 'sampling walks and fitting skip-gram',
        module: 'embeddings-of-structured-data/_shared/deepwalk',
        fn: 'deepWalk',
        input: () => input,
      }),
    ]
  }, [p, q, walksPerNode, length, contextWindow, epochs, seed])
  const job = useJob<DeepWalkResult>({ stages, inputs: [p, q, walksPerNode, length, contextWindow, epochs, seed] })
  const result = useLastResult(job.phase === 'done' ? job.result : undefined, undefined)
  const stale = job.phase === 'running'
  const plane = useMemo(() => (result ? principalPlane(result.vectors) : []), [result])
  const agreement = useMemo(
    () =>
      result
        ? {
            community: neighbourAgreement(result.vectors, G.community, 3),
            role: neighbourAgreement(result.vectors, ROLE, 3),
          }
        : undefined,
    [result],
  )
  const groups = useMemo(() => classes(colourBy, t), [colourBy, t])

  const buildGraph = useCallback(
    (fig: Figure) => {
      const ex = G.edges.flatMap(([a, b]) => [LAYOUT[a][0], LAYOUT[b][0], Number.NaN])
      const ey = G.edges.flatMap(([a, b]) => [LAYOUT[a][1], LAYOUT[b][1], Number.NaN])
      const trail = [...trace.nodes.slice(0, k + 1).map((i) => LAYOUT[i]), walker]
      return cartesian(
        [
          lines([
            { x: ex, y: ey, colour: t.muted, width: 1, opacity: 0.6 },
            { x: trail.map((v) => v[0]), y: trail.map((v) => v[1]), colour: t.fg, width: 2.5, opacity: 0.35 },
          ]),
          points([
            ...groups.map((g) => ({
              name: g.name,
              x: g.members.map((i) => LAYOUT[i][0]),
              y: g.members.map((i) => LAYOUT[i][1]),
              colour: g.colour,
              size: 10,
            })),
            { x: [walker[0]], y: [walker[1]], colour: t.fg, symbol: 'diamond', size: 15 },
            ...(step
              ? [
                  {
                    x: step.candidates.map((c) => LAYOUT[c][0]),
                    y: step.candidates.map((c) => LAYOUT[c][1]),
                    labels: step.probabilities.map((v) => formatNumber(v, { digits: 2 })),
                    labelPosition: 'top' as const,
                    labelColour: t.fg,
                    symbol: 'none',
                  },
                ]
              : []),
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          legend: false,
          x: { show: false, splitLine: false, limits: [-5.4, 5.4] },
          y: { show: false, splitLine: false, limits: [-2.6, 2.6] },
        },
      )
    },
    [trace, k, walker, step, groups, t],
  )

  const buildEmbedding = useCallback(
    (fig: Figure) =>
      cartesian(
        plane.length === G.n
          ? [
              points(
                groups.map((g) => ({
                  name: g.name,
                  x: g.members.map((i) => plane[i][0]),
                  y: g.members.map((i) => plane[i][1]),
                  colour: g.colour,
                  size: 9,
                  opacity: stale ? 0.4 : 1,
                })),
              ),
            ]
          : [],
        {
          figure: fig,
          title: 'skip-gram embedding, first two principal components',
          aspect: 'equal',
          x: { label: 'PC 1' },
          y: { label: 'PC 2' },
        },
      ),
    [plane, groups, stale],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      playback={playback}
      title="Walks become sentences, nodes become words"
      caption={`A graph of 28 nodes: two communities, each a hub (centre) joined to a ring of eight members with four leaves hanging off the ring, and a two-node bridge between them. Top: one node2vec walk from the start node, the diamond. Drag the diamond onto any node to start there, and play to step through the walk; the numbers are the probabilities of each possible next step, set by $p$ (going back) and $q$ (moving away from the previous node). Bottom: the skip-gram embedding (8 dimensions) fitted in the worker to ${walksPerNode} walks of ${length} steps from every node with a window of ${contextWindow}, shown by its first two principal components. The communities separate at every $p$ and $q$: nearest-neighbour agreement with the community stays near 0.96. Agreement with the role stays at or below its chance level, ${formatNumber(ROLE_CHANCE, { digits: 2 })}: two hubs in different communities share no walks, so their vectors are unrelated.${stale ? ` (Fitting: ${Math.round(100 * job.progress)}%.)` : ''}${job.phase === 'error' ? ` (The fit failed: ${String(job.error)}.)` : ''}`}
      controls={
        <>
          <NumberField
            label="return parameter $p$"
            value={p}
            onChange={(v) => set({ p: v })}
            min={0.125}
            max={8}
            log
            ladder={[0.25, 0.5, 1, 2, 4]}
          />
          <NumberField
            label="in-out parameter $q$"
            value={q}
            onChange={(v) => set({ q: v })}
            min={0.125}
            max={8}
            log
            ladder={[0.25, 0.5, 1, 2, 4]}
          />
          <NumberField
            label="walks per node"
            value={walksPerNode}
            onChange={(v) => set({ walksPerNode: v })}
            min={1}
            max={40}
            integer
            ladder={[2, 5, 10, 20, 40]}
          />
          <NumberField
            label="steps per walk"
            value={length}
            onChange={(v) => set({ length: v })}
            min={5}
            max={80}
            integer
            ladder={[10, 20, 40, 80]}
          />
          <NumberField
            label="context window $T$"
            value={contextWindow}
            onChange={(v) => set({ window: v })}
            min={1}
            max={10}
            integer
            ladder={[1, 2, 4, 8]}
          />
          <NumberField
            label="epochs"
            value={epochs}
            onChange={(v) => set({ epochs: v })}
            min={1}
            max={10}
            integer
            ladder={[1, 2, 5]}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={0} max={999} integer />
          <Choice
            label="colour by"
            value={colourBy}
            options={COLOUR_BY}
            onChange={(v) => set({ colourBy: v })}
            width="auto"
          />
          <div className="w-full">
            <Player
              controller={playback}
              stamp={(f) => `step ${Math.min(Math.floor(f / FRAMES_PER_STEP), steps)} of ${steps}`}
            />
          </div>
        </>
      }
      readouts={[
        {
          label: 'next step: back · same distance · outward',
          value: split ? split.map((v) => formatNumber(v, { digits: 2 })).join(' · ') : 'uniform (no previous node)',
        },
        {
          label: 'community agreement of 3 nearest neighbours',
          value: agreement ? formatNumber(agreement.community) : '—',
        },
        {
          label: `role agreement of 3 nearest neighbours (chance ${formatNumber(ROLE_CHANCE, { digits: 2 })})`,
          value: agreement ? formatNumber(agreement.role) : '—',
        },
      ]}
    >
      <div className="flex flex-col gap-4">
        <ResponsiveChart
          aspect={720 / 340}
          narrowAspect={1.4}
          build={buildGraph}
          overlay={
            <DraggablePoints
              points={[LAYOUT[start]]}
              constrain={(pt) => LAYOUT[nearestNode(pt)]}
              onChange={(pts) => {
                const pt = pts[0]
                if (pt) set({ start: nearestNode(pt) })
              }}
              colour={t.tab5}
              labels={['start node of the walk']}
            />
          }
        />
        <div className="mx-auto w-full max-w-md">
          <ResponsiveChart square build={buildEmbedding} />
        </div>
      </div>
    </FigureFrame>
  )
}
