import { landscapeStudy, type LandscapeInput, type LandscapeStudy } from './landscape-run'

/** Train the two networks, fit the curve between them and slice the landscape in the stage worker. */
export function study(input: LandscapeInput, progress: (fraction: number) => void): LandscapeStudy {
  return landscapeStudy(input, progress)
}
