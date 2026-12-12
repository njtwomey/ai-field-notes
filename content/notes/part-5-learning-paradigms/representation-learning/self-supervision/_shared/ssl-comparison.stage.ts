/**
 * The four self-supervised training runs and the scoring of the MethodComparison figure, in the site's stage worker
 * (about 2.2 s at the defaults).
 */
import { type ComparisonInput, type ComparisonResult, compareSelfSupervised } from './ssl-comparison'

/** One comparison for the figure's settings, with the progress of training. */
export function sslComparison(input: ComparisonInput, progress: (fraction: number) => void): ComparisonResult {
  return compareSelfSupervised(input, progress)
}
