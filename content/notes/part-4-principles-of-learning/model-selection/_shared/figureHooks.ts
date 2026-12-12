/**
 * Small helpers shared by the model-selection figures: the last finished result of a job (drawn faded while a new run
 * computes) and whole-decade ranges for log axes.
 */
import { useState } from 'react'
import { extentOf, type Range } from 'omai-render/figure'

/** The latest finished result of a job, held while a new run computes; `undefined` until the first run ends. */
export function useLastResult<R>(result: R | undefined): R | undefined {
  const [held, setHeld] = useState<R | undefined>(result)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

/** Whole decades around the positive finite values, for a log axis (`fallback` when there are none). */
export function decadeRange(values: Iterable<number>, fallback: Range = [0.1, 1]): Range {
  const positive = [...values].filter((v) => Number.isFinite(v) && v > 0)
  const [lo, hi] = extentOf(positive) ?? fallback
  const top = Math.ceil(Math.log10(hi))
  return [10 ** Math.floor(Math.log10(lo)), 10 ** (top === Math.floor(Math.log10(lo)) ? top + 1 : top)]
}
