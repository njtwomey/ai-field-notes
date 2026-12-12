/**
 * Small drawing helpers shared by the neural-architecture figures: palette slots by index, a padded axis range around
 * data, an axis range that only grows while its key stays the same, and many segments as one NaN-broken curve.
 */
import { useState } from 'react'
import { extentOf, niceRange, padRange, type Range, unionRange } from 'omai-render/figure'
import type { Tokens } from 'omai-render/theme'

/** The site palette's categorical slot k (ink past the last slot). */
export const slotColour = (t: Tokens, k: number): string =>
  [t.tab0, t.tab1, t.tab2, t.tab3, t.tab4, t.tab5, t.tab6, t.tab7][k] ?? t.fg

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

/** Bars of height `ys` centred on `xs` with half-width `w`: the bin edges and weights for a `histogram` layer. */
export function barBins(xs: readonly number[], ys: readonly number[], w = 0.4): { bins: number[]; weights: number[] } {
  return { bins: xs.flatMap((x) => [x - w, x + w]), weights: [...ys] }
}
