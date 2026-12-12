/**
 * Small React helpers shared by the model-selection figures: a settled copy of a figure's inputs (a heavy study reruns
 * once a control stops moving), the last finished result of a job (drawn faded while a new run computes) and an axis
 * range that only grows while its key stays the same.
 */
import { useEffect, useState } from 'react'
import { extentOf, niceRange, padRange, type Range, unionRange } from 'omai-render/figure'

/**
 * The value as it was when it last stopped changing for `ms` milliseconds. Pass a memoised object, so an unchanged
 * value keeps its identity and the settled copy does not loop.
 */
export function useSettled<T>(value: T, ms = 200): T {
  const [settled, setSettled] = useState(value)
  useEffect(() => {
    const id = setTimeout(() => setSettled(value), ms)
    return () => clearTimeout(id)
  }, [value, ms])
  return settled
}

/** The latest finished result of a job, held while a new run computes; `undefined` until the first run ends. */
export function useLastResult<R>(result: R | undefined): R | undefined {
  const [held, setHeld] = useState<R | undefined>(result)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

/** A padded, rounded range around the finite values (`fallback` when there are none). */
export function fitRange(values: Iterable<number>, fallback: Range = [-1, 1]): Range {
  const finite = [...values].filter(Number.isFinite)
  return niceRange(padRange(extentOf(finite) ?? fallback, 0.05))
}

/** Whole decades around the positive finite values, for a log axis (`fallback` when there are none). */
export function decadeRange(values: Iterable<number>, fallback: Range = [0.1, 1]): Range {
  const positive = [...values].filter((v) => Number.isFinite(v) && v > 0)
  const [lo, hi] = extentOf(positive) ?? fallback
  const top = Math.ceil(Math.log10(hi))
  return [10 ** Math.floor(Math.log10(lo)), 10 ** (top === Math.floor(Math.log10(lo)) ? top + 1 : top)]
}

/**
 * An axis range that only grows while `key` stays the same and restarts from `fit` when it changes, so a curve
 * recomputed with other settings does not rescale the axis under the reader.
 */
export function useHeldRange(fit: Range, key: string): Range {
  const [held, setHeld] = useState<{ key: string; range: Range }>({ key, range: fit })
  const next = held.key === key ? (unionRange([held.range, fit]) ?? fit) : fit
  if (held.key !== key || next[0] !== held.range[0] || next[1] !== held.range[1]) setHeld({ key, range: next })
  return next
}
