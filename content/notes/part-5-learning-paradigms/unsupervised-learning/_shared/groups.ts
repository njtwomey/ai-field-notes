import { MARKERS, type PointSet } from 'omai-render/charts'
import type { Tokens } from 'omai-render/theme'
import type { Point } from './datasets'

/** Most clusters given their own colour and marker; the palette has 8 slots and scatter plots should use few. */
export const MAX_COLOURED = 6

/** The palette slot colours in order (aifn `slot: k` = `slotColours(t)[k]`). */
const slotColours = (t: Tokens): string[] => [t.tab0, t.tab1, t.tab2, t.tab3, t.tab4, t.tab5, t.tab6, t.tab7]

/**
 * Point sets for a clustering, for omai-render's `points(...)` layer. Labels below 0 are noise. Clusters are numbered in
 * order of their first point, so a cluster keeps its colour while a parameter changes. Each of the first
 * `MAX_COLOURED` clusters with more than one point gets its own palette slot and marker; later clusters, singletons
 * and noise share one muted set named `mutedName`. Empty sets are left out.
 */
export function clusterSeries(t: Tokens, points: Point[], labels: number[], mutedName = 'noise or small'): PointSet[] {
  const size = new Map<number, number>()
  labels.forEach((l) => l >= 0 && size.set(l, (size.get(l) ?? 0) + 1))
  const slot = new Map<number, number>()
  labels.forEach((l) => {
    if (l >= 0 && (size.get(l) ?? 0) > 1 && !slot.has(l) && slot.size < MAX_COLOURED) slot.set(l, slot.size)
  })
  const colours = slotColours(t)
  const sets: PointSet[] = []
  for (let s = 0; s < slot.size; s++) {
    const idx = points.flatMap((_, i) => (slot.get(labels[i]) === s ? [i] : []))
    sets.push({
      name: `cluster ${s + 1}`,
      x: idx.map((i) => points[i][0]),
      y: idx.map((i) => points[i][1]),
      colour: colours[s],
      symbol: MARKERS[s % MARKERS.length],
    })
  }
  const rest = points.flatMap((_, i) => (slot.has(labels[i]) ? [] : [i]))
  if (rest.length)
    sets.push({
      name: mutedName,
      x: rest.map((i) => points[i][0]),
      y: rest.map((i) => points[i][1]),
      colour: t.muted,
      opacity: 0.7,
    })
  return sets
}
