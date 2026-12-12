import { coxLassoStudy, type CoxPathInput, type CoxPathResult } from '../_shared/cox-path'

/** The elastic-net Cox path and its cross-validated partial likelihood, in the stage worker. */
export function path(input: CoxPathInput, progress: (fraction: number) => void): CoxPathResult {
  return coxLassoStudy(input, progress)
}
