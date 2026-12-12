/**
 * The measures of the invariance figure for all five encoders, run in the site's stage worker (about half a second).
 */
import { ENCODERS, type EncoderId, makeEncoders, type Measures, measure, PARTS } from './invariance'

export interface InvarianceInput {
  readonly noise: number
  readonly seed: number
}

/** Each encoder's invariance error, equivariance error and probe accuracies at one noise level. */
export function invarianceMeasures(
  input: InvarianceInput,
  progress?: (fraction: number) => void,
): Record<EncoderId, Measures> {
  const encoders = makeEncoders(input.seed)
  const out = {} as Record<EncoderId, Measures>
  ENCODERS.forEach(({ value }, k) => {
    out[value] = measure(encoders[value], PARTS[value], input.noise, input.seed)
    progress?.((k + 1) / ENCODERS.length)
  })
  return out
}
