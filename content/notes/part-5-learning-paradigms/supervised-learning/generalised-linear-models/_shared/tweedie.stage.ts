import { purePremiumStudy, type PremiumInput, type PremiumResult } from './tweedie'

/** The pure-premium study (Tweedie GLM over a power grid, and frequency times severity), in the stage worker. */
export function premium(input: PremiumInput, progress: (fraction: number) => void): PremiumResult {
  return purePremiumStudy(input, progress)
}
