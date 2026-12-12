/**
 * Axis ranges for the online-experimentation figures that only grow while the figure is open (aifn's
 * `hold: 'union'`), so a curve recomputed for new settings does not rescale the axis under the reader.
 */
import { useState } from 'react'
import { extentOf, niceRange, padRange, type Range, unionRange } from 'omai-render/figure'

/** A padded, rounded range around the finite values (`fallback` when there are none). */
export function fitRange(values: Iterable<number>, fallback: Range = [0, 1]): Range {
  const finite = [...values].filter(Number.isFinite)
  return niceRange(padRange(extentOf(finite) ?? fallback, 0.04))
}

/** Whole decades around the positive finite values, for a log axis (`fallback` when there are none). */
export function decadeRange(values: Iterable<number>, fallback: Range = [0.1, 1]): Range {
  const positive = [...values].filter((v) => Number.isFinite(v) && v > 0)
  const [lo, hi] = extentOf(positive) ?? fallback
  const bottom = Math.floor(Math.log10(lo))
  const top = Math.ceil(Math.log10(hi))
  return [10 ** bottom, 10 ** (top === bottom ? top + 1 : top)]
}

/** The union of every range passed so far; it restarts from `fit` when `key` changes. */
export function useHeldRange(fit: Range, key = ''): Range {
  const [held, setHeld] = useState<{ key: string; range: Range }>({ key, range: fit })
  const next = held.key === key ? (unionRange([held.range, fit]) ?? fit) : fit
  if (held.key !== key || next[0] !== held.range[0] || next[1] !== held.range[1]) setHeld({ key, range: next })
  return next
}
