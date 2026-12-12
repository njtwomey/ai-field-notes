import { useCallback, useMemo } from 'react'
import { cartesian, histogram, lines, points, type Curve, type PointSet } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import type { Tokens } from 'omai-render/theme'
import { opticsOrdering } from 'omai-engine/cluster'
import { adjustedRandScore } from 'omai-engine/metrics'
import { nestedBlobs, opticsXi } from '../_shared/optics-xi'

/** Palette slot k of the site's categorical palette. */
const slotColour = (t: Tokens, k: number): string =>
  [t.tab0, t.tab1, t.tab2, t.tab3, t.tab4, t.tab5, t.tab6, t.tab7][k % 8] ?? t.fg

/** Bars at positions xs (width 0.8) with heights ys, as one histogram layer. */
const barLayer = (xs: number[], ys: number[], name: string, colour: string) =>
  histogram(xs, { bins: xs.flatMap((k) => [k - 0.4, k + 0.4]), weights: ys, name, colour, opacity: 1 })

/**
 * The ξ method on a reachability plot. Top: reachability in OPTICS order, bars coloured by the innermost ξ cluster,
 * steep downward and upward areas traced in ink, and every cluster as a bracket below the axis, one row per nesting
 * level. Bottom: the points coloured the same way.
 */
export function OpticsXi() {
  const t = useTokens()
  const { values, set } = useParams({ xi: 0.15, minSamples: 10, seed: 1 })
  const data = useMemo(() => nestedBlobs(values.seed), [values.seed])
  const order = useMemo(() => opticsOrdering(data.x, { minSamples: values.minSamples }), [data, values.minSamples])
  const xi = useMemo(() => opticsXi(order, values.xi, values.minSamples), [order, values.xi, values.minSamples])

  // Leaf labels renumbered from 0 in order of position, so colours run left to right along the plot.
  const leafColour = useMemo(() => {
    const seen = new Map<number, number>()
    for (const p of order.ordering) {
      const l = xi.labels[p]
      if (l >= 0 && !seen.has(l)) seen.set(l, seen.size)
    }
    return seen
  }, [order, xi])
  const leaves = leafColour.size
  const noise = xi.labels.filter((l) => l < 0).length
  const ari = useMemo(() => adjustedRandScore(data.truth, xi.labels).estimate.value, [data, xi])

  const plot = useMemo(() => {
    const r = order.ordering.map((p) => order.reachability[p])
    const finite = r.filter(Number.isFinite)
    const top = Math.max(...finite) * 1.1
    return { r, bars: r.map((v) => (Number.isFinite(v) ? v : top)), top }
  }, [order])

  // Nesting depth of each cluster: how many other clusters contain it.
  const brackets = useMemo(() => {
    const depth = xi.clusters.map(
      (c, i) =>
        xi.clusters.filter(
          (o, j) => j !== i && o.start <= c.start && o.end >= c.end && (o.start < c.start || o.end > c.end),
        ).length,
    )
    return { depth, levels: Math.max(0, ...depth) + 1 }
  }, [xi])

  const buildPlot = useCallback(
    (fig: Figure) => {
      const n = plot.bars.length
      const gap = plot.top * 0.07
      const byLeaf = new Map<number, number[]>()
      plot.bars.forEach((_, i) => {
        const l = xi.labels[order.ordering[i]]
        const key = l >= 0 ? (leafColour.get(l) ?? -1) : -1
        byLeaf.set(key, [...(byLeaf.get(key) ?? []), i])
      })
      const bars = [...byLeaf.entries()]
        .sort((a, b) => a[0] - b[0])
        .map(([k, idx]) =>
          barLayer(
            idx,
            idx.map((i) => plot.bars[i]),
            k < 0 ? 'noise' : `cluster ${k + 1}`,
            k < 0 ? t.muted : slotColour(t, k),
          ),
        )
      const steepCurve = (dir: 'down' | 'up'): Curve => {
        const x: number[] = []
        const y: number[] = []
        for (const a of xi.steep.filter((s) => s.direction === dir)) {
          // A steep area spans the bars from start to end + 1 (the drop or rise lands on the next bar).
          for (let i = a.start; i <= Math.min(a.end + 1, n - 1); i++) {
            x.push(i)
            y.push(plot.bars[i])
          }
          x.push(NaN)
          y.push(NaN)
        }
        return { name: `steep ${dir}`, x, y, colour: t.fg, width: 2, dash: dir === 'up' ? 'dashed' : 'solid' }
      }
      const marks: Curve[] = xi.clusters.map((c, i) => {
        const y = -gap * (brackets.levels - brackets.depth[i])
        return {
          name: `cluster ${c.start}–${c.end}`,
          x: [c.start - 0.4, c.start - 0.4, c.end + 0.4, c.end + 0.4],
          y: [y + gap * 0.4, y, y, y + gap * 0.4],
          colour: t.fg,
          width: 1.5,
        }
      })
      return cartesian([...bars, lines([steepCurve('down'), steepCurve('up'), ...marks])], {
        figure: fig,
        legend: false,
        x: { label: 'position in the OPTICS ordering', limits: [-1, n] },
        y: { label: 'reachability distance', limits: [-gap * (brackets.levels + 0.5), plot.top * 1.02] },
      })
    },
    [plot, xi, order, leafColour, brackets, t],
  )

  const buildScatter = useCallback(
    (fig: Figure) => {
      const groups = new Map<number, number[]>()
      data.x.forEach((_, p) => {
        const l = xi.labels[p]
        const key = l >= 0 ? (leafColour.get(l) ?? -1) : -1
        groups.set(key, [...(groups.get(key) ?? []), p])
      })
      const sets: PointSet[] = [...groups.entries()]
        .sort((a, b) => a[0] - b[0])
        .map(([k, idx]) => ({
          name: k < 0 ? 'noise' : `cluster ${k + 1}`,
          x: idx.map((p) => data.x[p][0]),
          y: idx.map((p) => data.x[p][1]),
          colour: k < 0 ? t.muted : slotColour(t, k),
          size: 6,
          opacity: k < 0 ? 0.7 : 0.9,
        }))
      return cartesian([points(sets)], {
        figure: fig,
        aspect: 'equal',
        legend: false,
        x: { label: 'x₁' },
        y: { label: 'x₂' },
      })
    },
    [data, xi, leafColour, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Reading clusters off the reachability plot with ξ"
      caption="Four blobs: a broad one of 100 points, two tight ones of 50 side by side, and one of 60. Top: reachability in OPTICS order, coloured by the innermost ξ cluster (grey: noise); the first bar, of infinite reachability, is drawn at the top. Ink traces the steep downward areas (solid) and steep upward areas (dashed), where reachability changes by a factor of at least 1 − ξ from one bar to the next. Each bracket below the axis is one cluster; lower rows nest inside higher ones. At ξ = 0.15 the method finds the four blobs as leaves, the two tight blobs together as a parent, and the whole data set. Lower ξ counts the ripples inside the broad blob as steep and cuts it into fragments with many noise points; higher ξ misses the shallow drops and merges or loses clusters."
      controls={
        <>
          <NumberField
            label="ξ"
            value={values.xi}
            onChange={(v) => set({ xi: v })}
            min={0.01}
            max={0.6}
            step={0.01}
            ladder={[0.05, 0.1, 0.15, 0.3]}
          />
          <NumberField
            label="minimum samples"
            value={values.minSamples}
            onChange={(v) => set({ minSamples: v })}
            min={3}
            max={40}
            integer
            ladder={[5, 10, 20]}
          />
          <NumberField label="seed" value={values.seed} onChange={(v) => set({ seed: v })} min={1} max={99} integer />
        </>
      }
      readouts={[
        { label: 'clusters (all levels)', value: String(xi.clusters.length) },
        { label: 'leaf clusters', value: String(leaves) },
        { label: 'noise points', value: String(noise) },
        { label: 'adjusted Rand index of the leaves', value: ari.toFixed(3) },
      ]}
    >
      <div className="flex flex-col gap-4">
        <ResponsiveChart aspect={720 / 300} narrowAspect={1.2} build={buildPlot} />
        <ResponsiveChart aspect={720 / 360} narrowAspect={1} build={buildScatter} />
      </div>
    </FigureFrame>
  )
}
