import { forestSurface, type SurfaceInput, type SurfaceResult } from './forest'

/** A two-moons forest with every tree's probabilities on the grid, in the stage worker. */
export function surface(input: SurfaceInput, progress: (fraction: number) => void): SurfaceResult {
  return forestSurface(input, progress)
}
