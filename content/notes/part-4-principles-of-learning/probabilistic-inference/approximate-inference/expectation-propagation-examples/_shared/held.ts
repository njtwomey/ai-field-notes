/**
 * Axis ranges for the expectation-propagation figures that grow and never shrink while a figure is open, so a curve
 * recomputed as a control moves does not rescale the axis under the reader. A `key` restarts the range when what the
 * axis shows changes (a new data set).
 */
import { niceRange, type Range } from 'omai-render/figure'
import { useHeldRange } from 'omai-render/react'

/** A range from 0 to the largest finite value seen so far (a density or factor axis with its floor at 0). */
export function useHeldTop(values: Iterable<number>, key = ''): Range {
  let top = 0
  for (const v of values) if (Number.isFinite(v) && v > top) top = v
  return useHeldRange([0, niceRange([0, (top > 0 ? top : 1) * 1.04])[1]], key)
}
