/**
 * Small drawing helpers shared by the unsupervised-learning figures: palette slots by index, grouped scatter points in
 * the site's slot colours, and an axis range that only grows while its key stays the same.
 */
import { useState } from 'react'
import type { PointSet } from 'omai-render/charts'
import { extentOf, niceRange, padRange, type Range, unionRange } from 'omai-render/figure'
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

/** A padded, rounded range around the finite values (`fallback` when there are none). */
export function fitRange(values: Iterable<number>, fallback: Range = [-1, 1]): Range {
  const finite = [...values].filter(Number.isFinite)
  return niceRange(padRange(extentOf(finite) ?? fallback, 0.05))
}

/**
 * An axis range that only grows while `key` stays the same and restarts from `fit` when it changes, so a recomputed
 * picture does not rescale the axis under the reader.
 */
export function useHeldRange(fit: Range, key = ''): Range {
  const [held, setHeld] = useState<{ key: string; range: Range }>({ key, range: fit })
  const next = held.key === key ? (unionRange([held.range, fit]) ?? fit) : fit
  if (held.key !== key || next[0] !== held.range[0] || next[1] !== held.range[1]) setHeld({ key, range: next })
  return next
}

/** A segment from one point to another. */
export type Segment = { readonly from: readonly [number, number]; readonly to: readonly [number, number] }

/** Many segments as one curve, broken by NaN between them (`x` and `y` for a `lines` curve). */
export function segmentCurve(segments: readonly Segment[]): { x: number[]; y: number[] } {
  return {
    x: segments.flatMap((s) => [s.from[0], s.to[0], Number.NaN]),
    y: segments.flatMap((s) => [s.from[1], s.to[1], Number.NaN]),
  }
}
