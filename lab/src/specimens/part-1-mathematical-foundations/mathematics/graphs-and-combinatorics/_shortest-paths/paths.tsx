import {
  aStarAlgorithm,
  dijkstraAlgorithm,
  graph,
  reconstructPath,
  type Graph,
  type PathSearchState,
} from 'omai-engine/graph'
import { keyFromPath, uniform } from 'omai-engine/random'
import { toFlat } from 'omai-engine/tensor'
import { useCallback, useMemo } from 'react'
import type { Figure } from 'omai-render/figure'
import { cartesian, heatmap } from 'omai-render/charts'
import {
  ControlPanel,
  FigureFrame,
  NumberField,
  Player,
  Readouts,
  ResponsiveChart,
  useParams,
  usePlayback,
  useTokens,
} from 'omai-render/react'
import { Sequence } from '../_shared/common'
import { frames, stateAt } from '../_shared/data'

const W = 21
const H = 13
const SOURCE = 0
const TARGET = H * W - 1

/** A random maze: each cell a wall with the given probability, the corners kept open. */
function maze(seed: number, density: number): { walls: boolean[]; graph: Graph } {
  const u = toFlat(uniform(keyFromPath(seed, 'graph-maze'), [H * W]))
  const walls = u.map((x, v) => v !== SOURCE && v !== TARGET && x < density)
  const edges: [number, number][] = []
  for (let r = 0; r < H; r++)
    for (let c = 0; c < W; c++) {
      const v = r * W + c
      if (walls[v]) continue
      if (c + 1 < W && !walls[v + 1]) edges.push([v, v + 1])
      if (r + 1 < H && !walls[v + W]) edges.push([v, v + W])
    }
  return { walls, graph: graph(edges, { nodes: H * W }) }
}

/** The Manhattan distance to the target: admissible and consistent on a 4-connected grid with unit steps. */
const manhattan = (v: number) => Math.abs(Math.floor(v / W) - (H - 1)) + Math.abs((v % W) - (W - 1))

const cell = (v: number) => `(${Math.floor(v / W)},${v % W})`
const CATEGORIES = ['wall', 'open', 'queued', 'expanded', 'path', 'current']

/** A frame of a search, copied out of the engine's state (which changes in place). */
type SearchFrame = {
  closed: number[]
  /** The queue, least priority first. */
  queue: { node: number; priority: number }[]
  expanded: number
  current: number
  path: number[] | null
}

const keep =
  (n: number) =>
  (s: PathSearchState): SearchFrame => {
    const queue: { node: number; priority: number }[] = []
    for (let v = 0; v < n; v++) if (s.queue.has(v)) queue.push({ node: v, priority: s.queue.priority(v) ?? 0 })
    queue.sort((a, b) => a.priority - b.priority || a.node - b.node)
    return {
      closed: Array.from(s.closed),
      queue,
      expanded: s.expanded.length,
      current: s.current,
      path: s.closed[TARGET] === 1 ? reconstructPath(s.predecessor, SOURCE, TARGET) : null,
    }
  }

/** Category codes per cell, rows bottom-up for the heatmap: maze row 0 goes on top. */
function grid(walls: boolean[], s: SearchFrame): number[][] {
  const code: number[] = walls.map((w) => (w ? 0 : 1))
  for (const e of s.queue) code[e.node] = 2
  s.closed.forEach((x, v) => {
    if (x === 1) code[v] = 3
  })
  for (const v of s.path ?? []) code[v] = 4
  if (s.current >= 0 && s.path === null) code[s.current] = 5
  return Array.from({ length: H }, (_, i) => code.slice((H - 1 - i) * W, (H - i) * W))
}

const queueItems = (s: SearchFrame) => s.queue.slice(0, 5).map((e) => `${cell(e.node)} ${e.priority}`)
const length = (s: SearchFrame) => (s.path === null ? NaN : s.path.length - 1)

export function MazeSpecimen() {
  const { values, set } = useParams({ seed: 3, density: 0.28 })
  const { seed, density } = values
  const t = useTokens()
  const { walls, graph: g } = useMemo(() => maze(seed, density), [seed, density])
  const runs = useMemo(() => {
    const n = 4 * H * W
    return [
      frames(dijkstraAlgorithm(g, SOURCE, { target: TARGET, weighted: false }), n, keep(g.n)),
      frames(aStarAlgorithm(g, SOURCE, TARGET, { heuristic: manhattan, weighted: false }), n, keep(g.n)),
    ] as const
  }, [g])
  const count = Math.max(runs[0].length, runs[1].length)
  const playback = usePlayback(count, { fps: 30 })
  const at = Math.min(playback.frame, count - 1)
  const d = stateAt(runs[0], at)
  const a = stateAt(runs[1], at)
  const zd = useMemo(() => grid(walls, d), [walls, d])
  const za = useMemo(() => grid(walls, a), [walls, a])
  const ramp = useMemo(() => [t.fg, t.bg, t.tab0, t.tab1, t.tab2, t.tab3], [t])
  const panel = useCallback(
    (z: number[][], title: string) => (fig: Figure) =>
      cartesian(
        [
          heatmap(z, {
            x: [0, W - 1],
            y: [0, H - 1],
            smooth: 'cells',
            ramp,
            range: [0, 5],
            colourBar: false,
            cellText: (v) => CATEGORIES[v] ?? '',
          }),
        ],
        {
          figure: fig,
          title,
          aspect: 'equal',
          x: { label: 'column', limits: [-0.5, W - 0.5] },
          y: { label: 'row', limits: [-0.5, H - 0.5], format: (v: number) => String(H - 1 - v) },
          legend: false,
        },
      ),
    [ramp],
  )
  const buildD = useMemo(() => panel(zd, 'Dijkstra: priority g'), [panel, zd])
  const buildA = useMemo(() => panel(za, 'A*: priority g + Manhattan h'), [panel, za])
  const swatch = (c: string, name: string) => (
    <span key={name} className="inline-flex items-center gap-1">
      <span className="inline-block size-3 rounded-sm border" style={{ background: c }} />
      {name}
    </span>
  )
  const done = at >= count - 1

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Dijkstra against A* on a grid maze"
      purpose="A* adds an admissible estimate of the distance left to Dijkstra's priority, so it expands fewer cells and still finds a shortest path."
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · maze" columns={2}>
            <NumberField
              label="maze"
              value={seed}
              onChange={(v) => set({ seed: v })}
              min={1}
              max={30}
              step={1}
              integer
            />
            <NumberField
              label="wall density"
              value={density}
              onChange={(v) => set({ density: v })}
              min={0.1}
              max={0.4}
              step={0.02}
            />
          </ControlPanel>
          <ControlPanel title="2 · expansion">
            <Player controller={playback} stamp={(f) => `step ${f} of ${count - 1}`} />
          </ControlPanel>
        </div>
      }
      playback={playback}
      caption="From the top-left cell to the bottom-right, moving in four directions at unit cost, by omai-engine's dijkstraAlgorithm and aStarAlgorithm. Each step pops the queued cell of least priority and expands it: Dijkstra's priority is the distance so far g, A*'s adds the Manhattan distance h to the goal, which never overestimates. Play to watch Dijkstra flood outwards while A* heads for the corner; both find a path of the same length (shown once each is done). The queues list their front entries as (row,col) priority."
    >
      <div className="flex w-full flex-col gap-3">
        <div className="flex flex-wrap gap-3 text-xs text-muted-foreground">
          {CATEGORIES.map((c, i) => swatch(ramp[i] ?? t.fg, c))}
        </div>
        <div className="grid w-full grid-cols-1 gap-2 md:grid-cols-2">
          <div className="min-w-0">
            <ResponsiveChart aspect={W / H} build={buildD} />
          </div>
          <div className="min-w-0">
            <ResponsiveChart aspect={W / H} build={buildA} />
          </div>
        </div>
        <div className="grid w-full grid-cols-1 gap-3 md:grid-cols-3">
          <div className="flex flex-col gap-1">
            <div className="text-sm font-medium">Dijkstra</div>
            <Readouts items={[{ label: 'expanded', value: d.expanded }]} />
            <Sequence label="queue" ends="least first" items={queueItems(d)} />
          </div>
          <div className="flex flex-col gap-1">
            <div className="text-sm font-medium">A*</div>
            <Readouts items={[{ label: 'expanded', value: a.expanded }]} />
            <Sequence label="queue" ends="least first" items={queueItems(a)} />
          </div>
          <div className="flex flex-col gap-1">
            <div className="text-sm font-medium">shortest path</div>
            <Readouts
              items={[
                {
                  label: 'length',
                  value: !done
                    ? '…'
                    : Number.isFinite(length(a))
                      ? `${length(a)} steps (Dijkstra ${length(d)})`
                      : 'no path',
                },
              ]}
            />
          </div>
        </div>
      </div>
    </FigureFrame>
  )
}
