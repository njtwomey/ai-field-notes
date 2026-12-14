import { useCallback, useMemo } from 'react'
import palette from '@design/palette.json'
import { bars, cartesian, heatmap, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggablePoints, FigureFrame, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import {
  neighbourPairs,
  routePositions,
  type ScanRoute,
  scanOrder,
  sequenceDistance,
  visibleTo,
} from '../../_shared/scan-orders'

const N = 8
const CENTRES = Array.from({ length: N }, (_, i) => i + 0.5)

type SchemeId = 'row' | 'both' | 'snake' | 'cross' | 'hilbert'
const SCHEMES: Record<SchemeId, { label: string; routes: ScanRoute[] }> = {
  row: { label: 'raster, one direction', routes: [{ order: 'row' }] },
  both: {
    label: 'raster, both directions (Vision Mamba)',
    routes: [{ order: 'row' }, { order: 'row', reverse: true }],
  },
  snake: { label: 'snake (boustrophedon)', routes: [{ order: 'snake' }] },
  cross: {
    label: 'rows and columns, both directions (VMamba)',
    routes: [
      { order: 'row' },
      { order: 'row', reverse: true },
      { order: 'column' },
      { order: 'column', reverse: true },
    ],
  },
  hilbert: { label: 'Hilbert curve', routes: [{ order: 'hilbert' }] },
}
const OPTIONS = (Object.keys(SCHEMES) as SchemeId[]).map((id) => ({ value: id, label: SCHEMES[id].label }))
const PAIRS = neighbourPairs(N, N)
/** Row r of the grid sits at chart y = N − r (row 0 at the top of a plain axis); ticks are labelled back to rows. */
const flipY = (y: number) => N - y
/** The grid lines as one NaN-broken curve. */
const GRID = (() => {
  const x: number[] = []
  const y: number[] = []
  for (let k = 0; k <= N; k++) (x.push(k, k, Number.NaN, 0, N, Number.NaN), y.push(0, N, Number.NaN, k, k, Number.NaN))
  return { x, y }
})()
const clampCell = (v: number) => Math.min(N - 1, Math.max(0, Math.floor(v)))

/** Scan orders over an 8 × 8 grid of patches: how far apart neighbouring patches land in the sequence. */
export function ScanOrders() {
  const t = useTokens()
  const { values: state, set } = useParams({ scheme: 'row' as SchemeId, col: 3, row: 4 })
  const scheme = SCHEMES[state.scheme]
  const col = Math.round(state.col)
  const row = Math.round(state.row)
  const cell = row * N + col

  const pos = useMemo(() => routePositions(scheme.routes, N, N), [scheme])
  // Each distinct route order as one NaN-broken path through the patch centres (chart coordinates).
  const paths = useMemo(() => {
    const kinds = [...new Set(scheme.routes.map((r) => r.order))]
    const x: number[] = []
    const y: number[] = []
    for (const kind of kinds) {
      for (const c of scanOrder(kind, N, N)) (x.push((c % N) + 0.5), y.push(flipY(Math.floor(c / N) + 0.5)))
      x.push(Number.NaN)
      y.push(Number.NaN)
    }
    return { x, y }
  }, [scheme])
  const distances = useMemo(() => PAIRS.map(([a, b]) => sequenceDistance(pos, a, b)), [pos])
  const histogram = useMemo(() => {
    const max = Math.max(...distances)
    const x = Array.from({ length: max }, (_, i) => i + 1)
    return { x, y: x.map((d) => distances.filter((v) => v === d).length) }
  }, [distances])

  // Rows bottom to top: chart row k holds grid row N − 1 − k.
  const z = useMemo(
    () =>
      CENTRES.map((_, k) => {
        const r = N - 1 - k
        return CENTRES.map((_, c) => {
          const other = r * N + c
          return visibleTo(pos, cell, other) ? sequenceDistance(pos, cell, other) : Number.NaN
        })
      }),
    [pos, cell],
  )
  const visible = z.flat().filter((v) => Number.isFinite(v)).length
  const neighbours = [
    [row - 1, col],
    [row + 1, col],
    [row, col - 1],
    [row, col + 1],
  ]
    .filter(([r, c]) => r >= 0 && r < N && c >= 0 && c < N)
    .map(([r, c]) => sequenceDistance(pos, cell, r * N + c))
  const mean = distances.reduce((a, d) => a + d, 0) / distances.length

  const buildGrid = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          heatmap(z, {
            x: CENTRES,
            y: CENTRES,
            smooth: 'cells',
            ramp: palette.sequential,
            range: [0, 63],
            label: 'sequence distance',
          }),
          lines([
            { name: 'grid', ...GRID, colour: t.muted, width: 1 },
            { name: 'scan path', ...paths, colour: t.fg, width: 1.5 },
          ]),
          points([{ name: 'marked patch', x: [col + 0.5], y: [flipY(row + 0.5)], colour: t.fg, size: 10 }]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          legend: false,
          x: { label: 'patch column', limits: [0, N] },
          y: { label: 'patch row', limits: [0, N], format: (v) => formatNumber(N - v) },
        },
      ),
    [z, paths, col, row, t],
  )
  const buildHistogram = useCallback(
    (fig: Figure) =>
      cartesian([bars(histogram.x.map(String), [{ name: 'pairs', values: histogram.y, colour: t.tab0 }])], {
        figure: fig,
        legend: false,
        x: { label: 'sequence distance between neighbouring patches' },
        y: { label: 'neighbouring pairs' },
      }),
    [histogram, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Scan orders over a grid of patches"
      controls={<Select label="scan" value={state.scheme} options={OPTIONS} onChange={(v) => set({ scheme: v })} />}
      caption="An 8 × 8 grid of image patches is read as a sequence. Left: the scan path (several overlaid for the four-route scan) and, coloured by sequence distance, the patches that the output at the marked patch can see; blank patches come later on every route and are invisible to it. Drag the marked patch. Right: the sequence distance of all 112 pairs of horizontally or vertically neighbouring patches, the smallest over the scan's routes. The raster order puts every vertical neighbour 8 steps away and lets a patch see only the patches above and to its left. The snake order makes the path continuous but keeps the average distance at 4.5. Running both directions makes every patch visible to every output. The four-route scan of VMamba puts every neighbour 1 step away on one of its routes. The Hilbert curve keeps small blocks together but separates a few neighbours by dozens of steps."
      readouts={[
        { label: 'mean neighbour distance', value: formatNumber(mean) },
        { label: 'largest neighbour distance', value: String(Math.max(...distances)) },
        { label: 'neighbours at distance 1', value: `${distances.filter((d) => d === 1).length} of 112` },
        { label: 'patches the marked output sees', value: `${visible} of 64` },
        { label: 'distances to its neighbours', value: neighbours.join(', ') },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          square
          build={buildGrid}
          overlay={
            <DraggablePoints
              points={[[col + 0.5, flipY(row + 0.5)]]}
              labels={['patch']}
              colour={t.tab1}
              onChange={(pts) => {
                const p = pts[0]
                if (p) set({ col: clampCell(p[0]), row: clampCell(flipY(p[1])) })
              }}
            />
          }
        />
        <ResponsiveChart className="min-w-0" aspect={360 / 280} narrowAspect={720 / 280} build={buildHistogram} />
      </div>
    </FigureFrame>
  )
}
