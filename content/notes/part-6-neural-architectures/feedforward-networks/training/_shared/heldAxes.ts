import { extentOf, type Range } from 'omai-render/figure'

/** The whole decades around the positive values (a held log axis grows a decade at a time). */
export function decades(values: readonly number[], fallback: Range = [0.1, 1]): Range {
  const [lo, hi] = extentOf(values.filter((v) => v > 0 && Number.isFinite(v))) ?? fallback
  return [10 ** Math.floor(Math.log10(lo)), 10 ** Math.ceil(Math.log10(hi))]
}
