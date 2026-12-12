import { useCallback, useMemo, useState } from 'react'
import { cutTree, dendrogram, type Merge } from 'omai-engine/cluster'
import { isTensor, toFlat, type Tensor } from 'omai-engine/tensor'
import { cartesian, lines, points as pointLayer } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, NumberField, Readouts, ResponsiveChart, useTokens } from 'omai-render/react'
import { classColour } from './ClassLegend'
import { formatValue } from './format'
import { registerView } from './registry'

export type DendrogramPanelProps = {
  /**
   * The merges of an agglomerative clustering: omai-engine `linkageMatrix` rows `[left, right, height, size]` (SciPy's
   * format), as an array or an [n − 1, 4] tensor.
   */
  merges: readonly Merge[] | Tensor
  /** Where the tree is cut (a merge height); merges above it are undone. */
  cut: number
  onCut: (height: number) => void
  /** Point labels (default the point ids). */
  leafLabels?: readonly string[]
  /** The clustered points [n, 2], drawn beside the tree in their clusters' colours. */
  points?: Tensor | readonly (readonly number[])[]
}

/** The merges as `Merge` rows, from an array or an [n − 1, 4] tensor. */
function mergeRows(merges: readonly Merge[] | Tensor): Merge[] {
  if (!isTensor(merges)) return merges.map((r): Merge => [r[0], r[1], r[2], r[3]])
  const flat = toFlat(merges)
  return Array.from({ length: merges.shape[0] ?? 0 }, (_, i): Merge => [
    flat[4 * i] ?? 0,
    flat[4 * i + 1] ?? 0,
    flat[4 * i + 2] ?? 0,
    flat[4 * i + 3] ?? 0,
  ])
}

/**
 * A dendrogram of agglomerative merges at their heights, drawn as elbows on a height axis from omai-engine
 * `dendrogram` (leaf order and link positions), and a cut (omai-engine `cutTree`): every cluster below the cut in its
 * own colour, the merges above it muted. Drag the cut line, or type its height; the number of clusters it gives is a
 * readout. With `points`, the points are drawn beside the tree in the same colours.
 */
export function DendrogramPanel({ merges, cut, onCut, leafLabels, points }: DendrogramPanelProps) {
  const t = useTokens()
  const list = useMemo(() => mergeRows(merges), [merges])
  const n = list.length + 1
  const top = list[list.length - 1]?.[2] ?? 1
  const labels = useMemo(() => cutTree(list, n, { height: cut }), [list, n, cut])
  const tree = useMemo(() => dendrogram(list, n), [list, n])
  const clusters = new Set(labels).size

  // The elbows of every merge, grouped by colour: a cluster's colour below the cut, muted above it.
  const elbows = useMemo(() => {
    const heightOf = (id: number) => (id < n ? 0 : (list[id - n]?.[2] ?? 0))
    const firstLeaf = (id: number): number => (id < n ? id : firstLeaf(list[id - n]?.[0] ?? 0))
    const byColour = new Map<string, { x: number[]; y: number[] }>()
    tree.links.forEach((link, i) => {
      const merge = list[i]
      if (!merge) return
      const below = link.height <= cut
      const colour = below ? classColour(t, labels[firstLeaf(n + i)] ?? 0) : t.muted
      const line = byColour.get(colour) ?? { x: [], y: [] }
      const [x0 = 0, x1 = 0] = link.childX
      line.x.push(x0, x0, x1, x1, Number.NaN)
      line.y.push(heightOf(merge[0]), link.height, link.height, heightOf(merge[1]), Number.NaN)
      byColour.set(colour, line)
    })
    return [...byColour.entries()].map(([colour, l]) => ({ colour, ...l }))
  }, [tree, list, n, cut, labels, t])

  const leafName = useCallback(
    (v: number) => {
      const i = Math.round(v)
      if (Math.abs(v - i) > 1e-6 || i < 0 || i >= n || n > 40) return ''
      const leaf = tree.leaves[i] ?? i
      return leafLabels?.[leaf] ?? String(leaf)
    },
    [tree, n, leafLabels],
  )
  const buildTree = useCallback(
    (fig: Figure) =>
      cartesian(
        [lines(elbows.map((e) => ({ x: e.x, y: e.y, colour: e.colour, width: e.colour === t.muted ? 1 : 1.8 })))],
        {
          figure: fig,
          legend: false,
          tooltip: false,
          x: {
            label: 'leaf',
            limits: [-0.5, n - 0.5],
            format: leafName,
            splitLine: false,
            ...(n <= 40 ? { ticks: { interval: 1 } } : {}),
          },
          y: { label: 'merge height', limits: [0, top * 1.05] },
        },
      ),
    [elbows, n, top, leafName, t],
  )

  const scatter = useMemo(() => {
    if (!points) return null
    const flat = isTensor(points) ? toFlat(points) : points.flatMap((r) => [r[0] ?? 0, r[1] ?? 0])
    const d = isTensor(points) ? (points.shape[1] ?? 2) : 2
    const m = Math.floor(flat.length / d)
    return {
      x: Array.from({ length: m }, (_, i) => flat[i * d] ?? 0),
      y: Array.from({ length: m }, (_, i) => flat[i * d + 1] ?? 0),
    }
  }, [points])
  const buildPoints = useCallback(
    (fig: Figure) => {
      if (!scatter) return cartesian([], { figure: fig })
      const ids = [...new Set(labels)].sort((a, b) => a - b)
      return cartesian(
        [
          pointLayer(
            ids.map((c) => {
              const at = labels.flatMap((l, i) => (l === c ? [i] : []))
              return {
                name: `cluster ${c}`,
                x: at.map((i) => scatter.x[i] ?? 0),
                y: at.map((i) => scatter.y[i] ?? 0),
                colour: classColour(t, c),
              }
            }),
          ),
        ],
        { figure: fig, legend: false, aspect: 'equal', x: { label: 'x₀' }, y: { label: 'x₁' } },
      )
    },
    [scatter, labels, t],
  )

  return (
    <div className="flex min-w-0 flex-col gap-3">
      <NumberField label="cut height" value={cut} min={0} max={top * 1.05} onChange={onCut} />
      <div className={scatter ? 'grid grid-cols-1 gap-2 md:grid-cols-[3fr_2fr]' : undefined}>
        <ResponsiveChart
          aspect={(scatter ? 432 : 720) / 280}
          build={buildTree}
          overlay={
            <DraggableLine axis="y" value={cut} onChange={onCut} min={0} max={top * 1.05} label="cut" colour={t.fg} />
          }
        />
        {scatter && <ResponsiveChart square build={buildPoints} />}
      </div>
      <Readouts
        items={[
          { label: 'clusters at the cut', value: clusters },
          { label: 'points', value: n },
          { label: 'top merge', value: formatValue(top) },
        ]}
      />
    </div>
  )
}

/** A dendrogram that holds its own cut, starting halfway up the top merge (for the registry). */
function DendrogramWithCut({ merges }: { merges: readonly Merge[] | Tensor }) {
  const [cut, setCut] = useState(() => {
    const rows = mergeRows(merges)
    return (rows[rows.length - 1]?.[2] ?? 0) / 2
  })
  return <DendrogramPanel merges={merges} cut={cut} onCut={setCut} />
}

// A linkage matrix is plain data; the view is drawn when asked for by key ('linkage/dendrogram').
registerView<readonly Merge[] | Tensor>({
  key: 'linkage/dendrogram',
  kind: 'linkage',
  description:
    'Agglomerative merges as a dendrogram at their heights, with a draggable cut colouring the clusters below it.',
  title: () => 'Dendrogram',
  render: (merges) => <DendrogramWithCut merges={merges} />,
})
