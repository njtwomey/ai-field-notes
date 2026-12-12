/**
 * The disentanglement-metrics study in the site's stage worker: six scores at each encoder angle, as plain arrays.
 */
import { type MetricsInput, type MetricsResult, metricsStudy } from './disentanglement-metrics'

/** Runs {@link metricsStudy} for the figure. */
export function metrics(input: MetricsInput, progress: (fraction: number) => void): MetricsResult {
  return metricsStudy(input, progress)
}
