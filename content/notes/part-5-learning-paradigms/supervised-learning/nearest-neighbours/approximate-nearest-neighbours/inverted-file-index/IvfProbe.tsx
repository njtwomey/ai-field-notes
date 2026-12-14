import { useCallback, useMemo, useState } from 'react'
import palette from '@design/palette.json'
import { cartesian, heatmap, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  DraggablePoints,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { blobs, dist2, kmeans2d, nearest, rankBy, type P } from '../_shared/geometry'
import { Generator } from 'omai-engine/random'
import { item, linspace, toFlat } from 'omai-engine/tensor'

const N = 1200
const NLIST = 24
const N_EVAL = 400
const GRID = toFlat(linspace(-5, 5, 81))
const RANGE: [number, number] = [0, 1]
const RECALL_RANGE: [number, number] = [0, 1]

/** An inverted file in 2-D: k-means cells, a query and the nprobe cells searched for it. */
export function IvfProbe() {
  const t = useTokens()
  const { values, set } = useParams({ nprobe: 2 })
  const { nprobe } = values
  const [query, setQuery] = useState<P>([0.4, 0.9])

  const world = useMemo(() => {
    const pts = blobs(N, 9, 0.75, 7)
    const { centres, assign } = kmeans2d(pts, NLIST, 3)
    // Each grid cell's coarse cell, for shading the searched region.
    const gridCell = GRID.map((y) => GRID.map((x) => nearest(centres, [x, y])))
    // Held-out queries from the same distribution, for the recall curve: the rank of each query's true
    // nearest neighbour's cell among the query's closest centroids decides the smallest nprobe that finds it.
    const g = new Generator(99)
    const queries = blobs(N_EVAL, 9, 0.75, 7).map((p): P => [
      p[0] + 0.3 * item(g.normal([])),
      p[1] + 0.3 * item(g.normal([])),
    ])
    const needed = queries.map((q) => rankBy(centres, q).indexOf(assign[nearest(pts, q)]) + 1)
    const recall = Array.from({ length: NLIST }, (_, w) => needed.filter((r) => r <= w + 1).length / N_EVAL)
    return { pts, centres, assign, gridCell, recall }
  }, [])

  const probed = useMemo(() => new Set(rankBy(world.centres, query).slice(0, nprobe)), [world, query, nprobe])
  const shade = useMemo(
    () =>
      heatmap(
        world.gridCell.map((row) => row.map((c) => (probed.has(c) ? 0.55 : 0))),
        { x: GRID, y: GRID, ramp: palette.sequential, range: RANGE, smooth: 'cells', label: 'searched' },
      ),
    [world, probed],
  )

  const truth = nearest(world.pts, query)
  const scanned = world.pts.flatMap((_, i) => (probed.has(world.assign[i]) ? [i] : []))
  const found = scanned.length
    ? scanned.reduce((b, i) => (dist2(world.pts[i], query) < dist2(world.pts[b], query) ? i : b))
    : -1
  const hit = found === truth

  const buildCells = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          shade,
          points([
            { name: 'points', x: world.pts.map((p) => p[0]), y: world.pts.map((p) => p[1]), colour: t.tab2, size: 4 },
            {
              name: 'centroids',
              x: world.centres.map((c) => c[0]),
              y: world.centres.map((c) => c[1]),
              colour: t.fg,
              symbol: 'diamond',
              size: 12,
            },
            {
              name: 'true nearest neighbour',
              x: [world.pts[truth][0]],
              y: [world.pts[truth][1]],
              colour: t.tab3,
              size: 10,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: '$x_1$', limits: [GRID[0], GRID[GRID.length - 1]] },
          y: { label: '$x_2$', limits: [GRID[0], GRID[GRID.length - 1]] },
        },
      ),
    [shade, world, truth, t],
  )

  const buildRecall = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: '1-recall@1', x: world.recall.map((_, i) => i + 1), y: world.recall, colour: t.tab0, width: 2 },
          ]),
        ],
        { figure: fig, x: { label: 'nprobe', limits: [1, NLIST] }, y: { label: '1-recall@1', limits: RECALL_RANGE } },
      ),
    [world, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Inverted file: which cells a query searches"
      caption={`${N} points (green) are clustered by $k$-means into ${NLIST} cells (ink diamonds are the centroids). A query compares itself with the ${NLIST} centroids, then scans only the points in its nprobe nearest cells, shaded blue. Drag the query towards a cell boundary: its true nearest neighbour (amber) can sit in a neighbouring cell, and nprobe = 1 misses it. Right: the fraction of ${N_EVAL} random queries whose true nearest neighbour lies in a searched cell. Drag the nprobe line or use the slider.`}
      controls={
        <NumberField
          label="cells searched, nprobe"
          value={nprobe}
          onChange={(v) => set({ nprobe: v })}
          min={1}
          max={NLIST}
          step={1}
          integer
        />
      }
      readouts={[
        {
          label: 'points scanned',
          value: `${scanned.length} of ${N} (${formatNumber((100 * scanned.length) / N)}%)`,
        },
        { label: 'distance computations', value: String(scanned.length + NLIST) },
        { label: 'true nearest neighbour found', value: hit ? 'yes' : 'no' },
        { label: '1-recall@1 at this nprobe', value: formatNumber(world.recall[nprobe - 1]) },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart
          aspect={1}
          build={buildCells}
          overlay={
            <DraggablePoints
              points={[query]}
              place
              colour={t.tab1}
              labels={['query']}
              onChange={(moved) => {
                const q = moved[0]
                if (q) setQuery([q[0], q[1]])
              }}
            />
          }
        />
        <ResponsiveChart
          aspect={1}
          build={buildRecall}
          overlay={
            <DraggableLine
              colour={t.tab1}
              axis="x"
              value={nprobe}
              onChange={(v) => set({ nprobe: Math.round(v) })}
              min={1}
              max={NLIST}
              step={1}
              label="nprobe"
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
