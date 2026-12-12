import { maskSweep, type SweepInput, type SweepResult } from './patch-masking'

/** Worker entry: interpolation error against mask ratio for the three masking strategies. */
export function patchMaskSweep(input: SweepInput, progress?: (fraction: number) => void): SweepResult {
  return maskSweep(input, progress)
}
