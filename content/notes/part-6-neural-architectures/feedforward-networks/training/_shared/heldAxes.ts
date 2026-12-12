import { useState } from 'react'
import { extentOf, type Range, unionRange } from 'omai-render/figure'

/** An axis range that only grows: the union of every range it has been given. */
export function useHeldRange(fit: Range): Range {
  const [held, setHeld] = useState<Range>(fit)
  const next = unionRange([held, fit]) ?? fit
  if (next[0] !== held[0] || next[1] !== held[1]) setHeld(next)
  return next
}

/** The whole decades around the positive values (a held log axis grows a decade at a time). */
export function decades(values: readonly number[], fallback: Range = [0.1, 1]): Range {
  const [lo, hi] = extentOf(values.filter((v) => v > 0 && Number.isFinite(v))) ?? fallback
  return [10 ** Math.floor(Math.log10(lo)), 10 ** Math.ceil(Math.log10(hi))]
}
