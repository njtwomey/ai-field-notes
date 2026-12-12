import { regularisedStudy, type PathInput, type PathResult } from './glm-path'

/** The regularised GLM path and its cross-validated deviance, in the stage worker. */
export function path(input: PathInput, progress: (fraction: number) => void): PathResult {
  return regularisedStudy(input, progress)
}
