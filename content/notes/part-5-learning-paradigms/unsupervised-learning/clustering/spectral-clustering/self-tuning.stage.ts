/** The global-lengthscale sweep of the self-tuning figure, run in the worker. */
import { globalScaleSweep, type ScaleSweep } from '../_shared/spectral-affinities'

export type { ScaleSweep }

export function selfTuningSweep(_input: Record<string, never>, progress: (fraction: number) => void): ScaleSweep {
  return globalScaleSweep(progress)
}
