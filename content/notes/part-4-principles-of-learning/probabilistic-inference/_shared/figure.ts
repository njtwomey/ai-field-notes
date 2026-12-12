/**
 * Small figure helpers shared by the probabilistic-inference figures: an axis range that holds what it has shown, so
 * a curve redrawn with other settings does not rescale the axis under the reader.
 */
import { useState } from 'react'
import { extentOf, niceRange, padRange, type Range, unionRange } from 'omai-render/figure'

/**
 * An axis range that only grows while `key` stays the same, and restarts from `fit` when it changes (a union hold).
 */
export function useHeldRange(fit: Range, key = ''): Range {
  const [held, setHeld] = useState<{ key: string; range: Range }>({ key, range: fit })
  const next = held.key === key ? (unionRange([held.range, fit]) ?? fit) : fit
  if (held.key !== key || next[0] !== held.range[0] || next[1] !== held.range[1]) setHeld({ key, range: next })
  return next
}

/**
 * A padded, rounded range of the finite values, with its low end pinned to `low` when given (a density axis from
 * 0); `fallback` when there are no finite values.
 */
export function fitRange(values: Iterable<number>, low?: number, fallback: Range = [0, 1]): Range {
  const e = extentOf(values)
  if (!e) return fallback
  const lo = low ?? e[0]
  const hi = Math.max(e[1], lo + 1e-12)
  const padded = padRange([lo, hi], 0.04)
  const nice = niceRange([low ?? padded[0], padded[1]])
  return [low ?? nice[0], nice[1]]
}
