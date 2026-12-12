/**
 * Axis ranges for the expectation-propagation figures that grow and never shrink while a figure is open, so a curve
 * recomputed as a control moves does not rescale the axis under the reader. A `key` restarts the range when what the
 * axis shows changes (a new data set).
 */
import { useState } from 'react'
import { niceRange, type Range, unionRange } from 'omai-render/figure'

/** The union of every range fitted so far while `key` stays the same (React's derived-state pattern). */
export function useHeldRange(fit: Range, key = ''): Range {
  const [held, setHeld] = useState<{ key: string; range: Range }>({ key, range: fit })
  const next = held.key === key ? (unionRange([held.range, fit]) ?? fit) : fit
  if (held.key !== key || next[0] !== held.range[0] || next[1] !== held.range[1]) setHeld({ key, range: next })
  return next
}

/** A range from 0 to the largest finite value seen so far (a density or factor axis with its floor at 0). */
export function useHeldTop(values: Iterable<number>, key = ''): Range {
  let top = 0
  for (const v of values) if (Number.isFinite(v) && v > top) top = v
  return useHeldRange([0, niceRange([0, (top > 0 ? top : 1) * 1.04])[1]], key)
}
