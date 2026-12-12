/** Log-axis ranges for the online-experimentation figures: whole decades around the data. */
import { extentOf, type Range } from 'omai-render/figure'

/** Whole decades around the positive finite values, for a log axis (`fallback` when there are none). */
export function decadeRange(values: Iterable<number>, fallback: Range = [0.1, 1]): Range {
  const positive = [...values].filter((v) => Number.isFinite(v) && v > 0)
  const [lo, hi] = extentOf(positive) ?? fallback
  const bottom = Math.floor(Math.log10(lo))
  const top = Math.ceil(Math.log10(hi))
  return [10 ** bottom, 10 ** (top === bottom ? top + 1 : top)]
}
