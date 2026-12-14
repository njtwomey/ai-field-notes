import { useCallback, useMemo } from 'react'
import { cartesian, lines, points as pointLayer } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { blobs, type Point } from '../../_shared/datasets'
import { clusterSeries } from '../../_shared/groups'
import { agglomerate, cut, dendrogram, type Linkage } from '../_shared/agglomerate'

const LINKAGES = [
  { value: 'single', label: 'single' },
  { value: 'complete', label: 'complete' },
  { value: 'average', label: 'average' },
  { value: 'ward', label: 'Ward' },
] as const satisfies readonly { value: Linkage; label: string }[]

/** Three blobs, two of them joined by a thin bridge of points that single linkage chains along. */
function data(): Point[] {
  const { points } = blobs(
    [
      [0, 0],
      [4, 0.5],
      [2, 3.5],
    ],
    [9, 9, 9],
    [0.45, 0.45, 0.45],
    4,
  )
  const bridge: Point[] = [0.9, 1.6, 2.3, 3.0].map((x, i) => [x, 0.15 + 0.1 * (i % 2)])
  return [...points, ...bridge]
}

/** The old slider's step of 0.005, within [0, 1]. */
const snapFraction = (v: number) => Number((Math.round(Math.min(1, Math.max(0, v)) / 0.005) * 0.005).toFixed(3))

export function DendrogramCut() {
  const t = useTokens()
  const points = useMemo(() => data(), [])
  const { values, set } = useParams({ linkage: 'single' as Linkage, cutAt: 0.55 })
  const { linkage, cutAt } = values
  const merges = useMemo(() => agglomerate(points, linkage), [points, linkage])
  const top = merges[merges.length - 1].height
  // The cut is a fraction of the tallest merge, so it stays meaningful when the linkage rescales the tree.
  const height = cutAt * top
  const labels = useMemo(() => cut(points.length, merges, height), [points, merges, height])
  const tree = useMemo(() => dendrogram(points.length, merges), [points, merges])
  const k = new Set(labels).size
  const n = points.length

  const buildTree = useCallback(
    (fig: Figure) =>
      cartesian([lines([{ name: 'dendrogram', x: tree.x, y: tree.y, colour: t.fg, width: 2 }])], {
        figure: fig,
        x: { label: 'leaf order', limits: [-1, n] },
        y: { label: 'merge height', limits: [0, top * 1.05] },
      }),
    [tree, n, top, t],
  )

  const buildScatter = useCallback(
    (fig: Figure) =>
      cartesian([pointLayer(clusterSeries(t, points, labels, 'other points'))], {
        figure: fig,
        x: { label: '$x_1$', limits: [-1.5, 5.5] },
        y: { label: '$x_2$', limits: [-1.5, 5] },
      }),
    [points, labels, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Cutting a dendrogram"
      caption="Left: the dendrogram, in which each horizontal bar joins two clusters at the height of their linkage distance. Drag the cut line up or down, or use the slider: every bar below the line is applied, and the clusters are what remains. Right: the points coloured by cluster at that cut, with single-point clusters and clusters beyond the sixth in grey. Single linkage chains the two lower blobs together along the bridge of points; complete, average and Ward linkage separate them."
      controls={
        <>
          <Select label="linkage" value={linkage} options={LINKAGES} onChange={(v) => set({ linkage: v })} />
          <NumberField
            label="cut height (fraction of the tallest merge)"
            value={cutAt}
            onChange={(v) => set({ cutAt: v })}
            min={0}
            max={1}
            step={0.005}
          />
        </>
      }
      readouts={[
        { label: 'cut height', value: formatNumber(height) },
        { label: 'clusters', value: String(k) },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          aspect={720 / 340}
          narrowAspect={350 / 340}
          build={buildTree}
          overlay={
            <DraggableLine
              colour={t.tab0}
              axis="y"
              value={height}
              min={0}
              max={top}
              label="cut"
              onChange={(y) => set({ cutAt: snapFraction(y / top) })}
            />
          }
        />
        <ResponsiveChart className="min-w-0" aspect={720 / 340} narrowAspect={350 / 340} build={buildScatter} />
      </div>
    </FigureFrame>
  )
}
