import { useCallback, useEffect, useMemo } from 'react'
import { cartesian, lines, points, type Curve, type PointSet } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, Player, ResponsiveChart, useParams, usePlayback, useTokens } from 'omai-render/react'
import { Diagram } from '@/components/diagram/Diagram'
import type { DiagramSpec } from '@/components/diagram/types'
import { birchRun, blobStream } from '../_shared/cf-tree'

/** A circle as a closed polyline, NaN-separated from the next. */
function circle(cx: number, cy: number, r: number, xs: number[], ys: number[]) {
  for (let s = 0; s <= 32; s++) {
    const a = (2 * Math.PI * s) / 32
    xs.push(cx + r * Math.cos(a))
    ys.push(cy + r * Math.sin(a))
  }
  xs.push(NaN)
  ys.push(NaN)
}

/**
 * BIRCH reading a stream of 120 points one at a time: the leaf subclusters as circles of their radius, and the
 * clustering-feature tree drawn below. At the end the subclusters are grouped into three clusters by Ward linkage.
 */
export function CfTreeStream() {
  const t = useTokens()
  const { values, set } = useParams({ threshold: 0.5, branching: 4, seed: 5 })
  const data = useMemo(() => blobStream(values.seed), [values.seed])
  const run = useMemo(
    () => birchRun(data.x, data.y, values.threshold, values.branching),
    [data, values.threshold, values.branching],
  )
  const pb = usePlayback(run.frames.length, { fps: 60 })
  const { pause, seek } = pb
  useEffect(() => {
    pause()
    seek(0)
  }, [run, pause, seek])
  const at = Math.min(pb.frame, run.frames.length - 1)
  const frame = run.frames[at]
  const done = at === run.frames.length - 1
  const slots = useMemo(() => [t.tab0, t.tab1, t.tab2], [t])

  const build = useCallback(
    (fig: Figure) => {
      const seen = data.x.slice(0, frame.inserted)
      const curves: Curve[] = []
      if (done) {
        for (let c = 0; c < 3; c++) {
          const xs: number[] = []
          const ys: number[] = []
          frame.subclusters.forEach((s, j) => {
            if (run.subclusterLabels[j] === c) circle(s.centre[0], s.centre[1], Math.max(s.radius, 0.04), xs, ys)
          })
          if (xs.length) curves.push({ name: `cluster ${c + 1}`, x: xs, y: ys, colour: slots[c], width: 2 })
        }
      } else {
        const xs: number[] = []
        const ys: number[] = []
        frame.subclusters.forEach((s) => circle(s.centre[0], s.centre[1], Math.max(s.radius, 0.04), xs, ys))
        if (xs.length) curves.push({ name: 'leaf subclusters', x: xs, y: ys, colour: t.tab0, width: 1.5 })
      }
      const sets: PointSet[] = []
      if (seen.length)
        sets.push({ name: 'points read', x: seen.map((p) => p[0]), y: seen.map((p) => p[1]), colour: t.muted, size: 4 })
      if (frame.inserted > 0 && !done) {
        const p = data.x[frame.inserted - 1]
        sets.push({ name: 'newest point', x: [p[0]], y: [p[1]], colour: t.fg, symbol: 'diamond', size: 14 })
      }
      return cartesian([...(curves.length ? [lines(curves)] : []), ...(sets.length ? [points(sets)] : [])], {
        figure: fig,
        aspect: 'equal',
        legend: false,
        x: { label: '$x_1$', limits: [-2, 6.5] },
        y: { label: '$x_2$', limits: [-2.5, 6] },
      })
    },
    [data, frame, done, run.subclusterLabels, slots, t],
  )

  const spec: DiagramSpec = useMemo(
    () => ({
      nodes: frame.tree.map((n) => ({
        id: `n${n.id}`,
        x: 1.3 * n.x,
        y: 1.4 * n.depth,
        w: 1.1,
        h: 0.6,
        shape: 'box' as const,
        label: String(n.points),
        small: true,
        tone: n.leaf ? 0 : ('neutral' as const),
      })),
      edges: frame.tree
        .filter((n) => n.parent >= 0)
        .map((n) => ({ from: `n${n.parent}`, to: `n${n.id}`, route: 'straight' as const, arrow: 'none' as const })),
      unit: 32,
      maxScale: 1.2,
    }),
    [frame],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      playback={pb}
      title="BIRCH reads a stream into a clustering-feature tree"
      caption={`120 points from three Gaussian blobs arrive one at a time. Each joins the nearest leaf subcluster if the subcluster's radius stays at most the threshold, and otherwise starts a new one; a node holding more entries than the branching factor splits in two, and a split that reaches the root adds a level. Top: the points read so far (grey), the newest one (ink diamond) and every leaf subcluster as a blue circle of its radius, computed from its count, linear sum and sum of squares alone. Bottom: the tree, each box labelled with the number of points below it, leaves tinted. At the last frame the leaf subclusters are grouped into three clusters by Ward linkage, coloured blue, orange and green. Lower the threshold for more, smaller subclusters; lower the branching factor for a deeper tree.`}
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap gap-3">
            <NumberField
              label="threshold $T$ (radius)"
              value={values.threshold}
              onChange={(v) => set({ threshold: v })}
              min={0.1}
              max={2}
              step={0.05}
              ladder={[0.3, 0.5, 0.8, 1.2]}
            />
            <NumberField
              label="branching factor $B$"
              value={values.branching}
              onChange={(v) => set({ branching: v })}
              min={2}
              max={10}
              integer
              ladder={[3, 4, 6, 8]}
            />
            <NumberField
              label="data seed"
              value={values.seed}
              onChange={(v) => set({ seed: v })}
              min={0}
              max={99}
              integer
            />
          </div>
          <Player controller={pb} stamp={(f) => `${Math.min(f, run.frames.length - 1)} of ${data.x.length} points`} />
        </div>
      }
      readouts={[
        { label: 'points read', value: String(frame.inserted) },
        { label: 'leaf subclusters', value: String(frame.subclusters.length) },
        { label: 'tree height', value: String(frame.height) },
        { label: 'ARI of the three final clusters', value: run.ari.toFixed(2) },
      ]}
    >
      <ResponsiveChart aspect={720 / 340} build={build} />
      <div className="mt-2 overflow-x-auto">
        {frame.tree.length ? (
          <Diagram spec={spec} ariaLabel="The clustering-feature tree after the points read so far" />
        ) : null}
      </div>
    </FigureFrame>
  )
}
