import type { Distribution } from 'omai-engine/dists'
import { distributionRange as centralRange } from 'omai-render/charts'

const DISCRETE = new Set(['integerInterval', 'boolean', 'counts'])

/** Whether a distribution's support is discrete (integers, booleans or counts). */
export const isDiscrete = (d: Distribution): boolean => DISCRETE.has(d.support.kind)

/**
 * The x range a univariate view shows by default: omai-render's `distributionRange` over the central 99.6% (the
 * 0.002–0.998 quantiles, or the mean ± 4 standard deviations without a quantile function), padded by 5% on each side
 * for a continuous law and widened to the integers one beyond each end for a discrete one.
 */
export function distributionRange(d: Distribution): [number, number] {
  const [lo, hi] = centralRange(d, 0.996)
  if (!isDiscrete(d)) {
    const pad = 0.05 * (hi - lo)
    return [lo - pad, hi + pad]
  }
  return [Math.floor(lo) - 1, Math.ceil(hi) + 1]
}
