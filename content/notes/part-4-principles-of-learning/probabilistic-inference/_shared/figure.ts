/** Small figure helpers shared by the probabilistic-inference figures: a zero-based axis range for densities. */
import { extentOf, resolveLimits, type Range } from 'omai-render/figure'

/**
 * The padded, rounded range of the finite values with zero included, and a zero end kept on the axis (no padding below
 * a baseline of zero): the y range of a density. [0, 1] when nothing is finite.
 */
export const zeroRange = (values: Iterable<number>): Range =>
  resolveLimits({ kind: 'auto', includeZero: true, nice: true, pad: 0.04 }, extentOf(values))
