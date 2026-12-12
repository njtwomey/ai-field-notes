import { useState } from 'react'
import { extentOf, niceRange, padRange, unionRange, type Range } from 'omai-render/figure'

/**
 * A range that only grows while `key` stays the same and restarts when it changes (aifn's `hold: 'union', key`), fitted
 * to the finite values given.
 */
export function useHeldRange(values: readonly number[], key: string): Range {
  const finite = values.filter(Number.isFinite)
  const fit = niceRange(padRange(extentOf(finite) ?? [0, 1], 0.05))
  const [held, setHeld] = useState({ key, range: fit })
  const next = held.key === key ? (unionRange([held.range, fit]) ?? fit) : fit
  if (held.key !== key || next[0] !== held.range[0] || next[1] !== held.range[1]) setHeld({ key, range: next })
  return next
}
