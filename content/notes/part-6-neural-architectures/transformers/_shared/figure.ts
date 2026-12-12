/**
 * Figure plumbing shared by the transformer notes: an axis range fitted to data with ticks at round values, a range
 * that only grows while the data changes, starting again when its key changes, and the last finished result of a job.
 */
import { useState } from 'react'
import { extentOf, niceRange, padRange, unionRange } from 'omai-render/figure'

/** An axis range. */
export type Range = [number, number]

/** Width over height of a plot of the given height on a 720 px page width (280 px is the usual plot height). */
export const plotAspect = (height = 280) => 720 / height

/**
 * The range of some values rounded out to whole ticks, with optional fixed ends (an undefined end fits the data).
 */
export function fitRange(
  values: Iterable<number>,
  fixed: readonly [number | undefined, number | undefined] = [undefined, undefined],
): Range {
  const finite = [...values].filter(Number.isFinite)
  const [lo, hi] = extentOf(finite) ?? [0, 1]
  const nice = niceRange(padRange([fixed[0] ?? lo, fixed[1] ?? hi], 0.02))
  return [fixed[0] ?? nice[0], fixed[1] ?? nice[1]]
}

/** An axis range that only grows, so an axis does not jump while the data changes; it refits when `key` changes. */
export function useHeldRange(fit: Range, key = ''): Range {
  const [held, setHeld] = useState({ key, range: fit })
  const next: Range = held.key === key ? ((unionRange([held.range, fit]) as Range | undefined) ?? fit) : fit
  if (held.key !== key || next[0] !== held.range[0] || next[1] !== held.range[1]) setHeld({ key, range: next })
  return next
}

/**
 * The latest finished result of a job, held while the next one runs, so that a figure keeps showing its last result
 * instead of going blank.
 *
 * @param result - The job's result when it is done, else `undefined`.
 * @returns The current result, or the last one while a new one is computed.
 */
export function useLastResult<R>(result: R | undefined): R | undefined {
  const [held, setHeld] = useState<R | undefined>(undefined)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}
