/**
 * The toy DINO run of the DinoCollapse figure, in the site's stage worker (about 0.8 s at 400 steps).
 */
import { type DinoInput, type DinoResult, dinoRun } from './dino-toy'

/** One run for the figure's settings, with the progress of training. */
export function dinoToy(input: DinoInput, progress: (fraction: number) => void): DinoResult {
  return dinoRun(input, progress)
}
