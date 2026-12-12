/**
 * Small drawing helpers shared by the unsupervised-learning figures: palette slots by index and grouped scatter points
 * in the site's slot colours.
 */
import type { PointSet } from 'omai-render/charts'
import type { Tokens } from 'omai-render/theme'

/** The site palette's categorical slot k (ink past the last slot). */
export const slotColour = (t: Tokens, k: number): string =>
  [t.tab0, t.tab1, t.tab2, t.tab3, t.tab4, t.tab5, t.tab6, t.tab7][k] ?? t.fg

/** Marker shapes by group index, as the grouped scatter points of the earlier figures drew them. */
export const GROUP_SYMBOLS = ['circle', 'rect', 'triangle', 'diamond', 'pin', 'arrow', 'roundRect', 'circle'] as const

/**
 * One point set per group, in palette slot g with marker shape g, named `names[g]` (sets with no points are skipped).
 *
 * @param t - The resolved tokens (`useTokens()`).
 * @param x - The x coordinates.
 * @param y - The y coordinates.
 * @param group - The group index of every point.
 * @param names - The group names, by index.
 * @param extra - Settings for every set (size, opacity).
 */
export function groupedPoints(
  t: Tokens,
  x: readonly number[],
  y: readonly number[],
  group: readonly number[],
  names: readonly string[],
  extra: Partial<PointSet> = {},
): PointSet[] {
  return names.flatMap((name, g) => {
    const idx = group.flatMap((v, i) => (v === g ? [i] : []))
    if (idx.length === 0) return []
    return [
      {
        name,
        x: idx.map((i) => x[i]),
        y: idx.map((i) => y[i]),
        colour: slotColour(t, g),
        symbol: GROUP_SYMBOLS[g % GROUP_SYMBOLS.length],
        ...extra,
      },
    ]
  })
}
